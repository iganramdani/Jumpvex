package com.jumpropeai.ai.signal

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs

/**
 * Canonical 24-channel AI Engine v20/v21 (`JVF8`) feature vector aligned in `CLOCK_MONOTONIC` milliseconds.
 * Shared bit-for-bit between Python VM `extract_poses.py` and Android/JVM Kotlin.
 */
data class FeatureFrame(
    var timestampMs: Long,
    var channels: FloatArray, // length == NUM_CHANNELS (24)
    var torsoScalePx: Float,
    var legScalePx: Float,
    var meanDistalConf: Float,
    var hasWorld3D: Boolean,
    var isFrontFacing: Boolean,
    var ankleJerkNormPerSec3: Float = 0f,
    var landingAsymmetryNorm: Float = 0f,
    var isTripJerkFlag: Boolean = false,
    var isWalkingStepFlag: Boolean = false,
    var wristZOffsetNorm: Float = 0f
) {
    companion object {
        const val LEGACY_V18_NUM_CHANNELS = 20
        const val NUM_CHANNELS = 24

        val CHANNEL_NAMES: Array<String> = arrayOf(
            "hipMidYNorm",            // 0
            "shoulderMidYNorm",       // 1
            "leftAnkleYNorm",         // 2
            "rightAnkleYNorm",        // 3
            "ankleDiffYNorm",         // 4
            "leftKneeFlexRad",        // 5
            "rightKneeFlexRad",       // 6
            "kneeDiffYNorm",          // 7
            "leftFootPitch",          // 8
            "rightFootPitch",         // 9
            "wristSpanNorm",          // 10
            "wristCrossXNorm",        // 11
            "wristDiffZNorm",         // 12 (0f when hasWorld3D == false)
            "cameraYawRatio",         // 13
            "torsoScaleRatio",        // 14
            "meanDistalConf",         // 15
            "audioHpssWhipFlux",      // 16
            "audioLocalMadZ",         // 17
            "opticalKneeAnkleEnergy", // 18
            "ankleStanceWidthNorm",    // 19 (pure 2D horizontal ankle spread normalized by torso scale)
            "wristMidYRelHip",        // 20 (pure 2D vertical wrist height above hip, normalized by torso scale)
            "wristDiffYNorm",         // 21 (pure 2D vertical left-minus-right wrist asymmetry, normalized by torso scale)
            "comVertKeRatio",         // 22 (pure 2D dimensionless vertical-to-total hip kinetic energy ratio 0..1, 15-frame EMA)
            "elbowRelShoulderY"       // 23 (pure 2D vertical elbow drop below shoulder, normalized by torso scale)
        )

        /** 8-byte SHA-256 prefix of the ordered 24-channel names - verified in JVX9/JVF8 headers. */
        val CHANNEL_SCHEMA_SHA256_PREFIX: ByteArray by lazy {
            val md = MessageDigest.getInstance("SHA-256")
            md.update(CHANNEL_NAMES.joinToString(",").toByteArray(Charsets.UTF_8))
            md.digest().copyOf(8)
        }

        /** Frozen legacy 20-channel v18 contract (ch19 was opticalSubFootRopeEnergy before Wave 15). */
        val LEGACY_V18_CHANNEL_NAMES: Array<String> = arrayOf(
            "hipMidYNorm",            // 0
            "shoulderMidYNorm",       // 1
            "leftAnkleYNorm",         // 2
            "rightAnkleYNorm",        // 3
            "ankleDiffYNorm",         // 4
            "leftKneeFlexRad",        // 5
            "rightKneeFlexRad",       // 6
            "kneeDiffYNorm",          // 7
            "leftFootPitch",          // 8
            "rightFootPitch",         // 9
            "wristSpanNorm",          // 10
            "wristCrossXNorm",        // 11
            "wristDiffZNorm",         // 12
            "cameraYawRatio",         // 13
            "torsoScaleRatio",        // 14
            "meanDistalConf",         // 15
            "audioHpssWhipFlux",      // 16
            "audioLocalMadZ",         // 17
            "opticalKneeAnkleEnergy", // 18
            "opticalSubFootRopeEnergy"// 19
        )

        /** 8-byte SHA-256 prefix of the legacy 20-channel v18 contract for bundled v18 model compatibility. */
        val LEGACY_V18_CHANNEL_SCHEMA_SHA256_PREFIX: ByteArray by lazy {
            val md = MessageDigest.getInstance("SHA-256")
            md.update(LEGACY_V18_CHANNEL_NAMES.joinToString(",").toByteArray(Charsets.UTF_8))
            md.digest().copyOf(8)
        }
    }
}

/**
 * AI Engine v20/v21 / [AI-20] - Unified Zero-GC Kinematic Signal Extractor routed through
 * `JumpvexNativeBridge.extractJvf8StepDirect` (Rust JNI SSoT with exact Zero-GC JVM fallback).
 */
class KinematicSignalExtractor(
    private val useHalpe26: Boolean = false
) {

    companion object {
        private val ALL_LANDMARKS: Array<BodyLandmark> = BodyLandmark.entries.toTypedArray()
        const val DISTAL_MIN_CONF = 0.40f
        const val CORE_MIN_CONF = 0.35f
        const val NOMINAL_DT_NS = 33_333_333L
        const val NOMINAL_DT_SEC = 1f / 30f
        const val DT_DEVIATION_THRESHOLD = 0.20f
        const val MAX_RESAMPLE_STEPS = 6
        const val MAX_DERIVATIVE_DT_NS = 500_000_000L

        // [SIG-01] Adaptive One-Euro Filter parameters (mirrored in training/vm_pipeline/extract_poses.py)
        const val ONE_EURO_MIN_CUTOFF = 1.2f
        const val ONE_EURO_BETA = 0.05f
        const val ONE_EURO_D_CUTOFF = 1.0f
        const val ONE_EURO_WINDOW = 16

        // [CAM-02] Ankle jerk trip detection, walking rejection & 3D wrist-Z EB disambiguation
        const val MAX_JERK_ABS = 20_000f
        const val TRIP_JERK_THRESHOLD = 4_500f
        const val TRIP_ASYMMETRY_THRESHOLD = 0.35f
        const val TRIP_CATASTROPHIC_JERK_THRESHOLD = 8_500f
        const val TRIP_CATASTROPHIC_ACCEL_MAX = -160f
        const val WALKING_ANKLE_ASYM_MIN = 0.20f
        const val WALKING_MAX_HIP_LIFT = 0.045f
        const val WALKING_MAX_HIP_VEL = 0.95f
        const val WALKING_MAX_ANKLE_VEL = 2.4f
        const val WALKING_PLANTED_ANKLE_MAX = 0.025f

        /**
         * Engine-layer native core availability query (keeps `ui/` isolated from `JumpvexNativeBridge`).
         */
        fun isNativeCoreAvailable(): Boolean = JumpvexNativeBridge.isAvailable()

        /**
         * Resamples an offline feature sequence onto the fixed 33.333 ms (30 FPS) temporal grid
         * when median inter-frame dt deviates > 20% from 33.333 ms (e.g., 60 FPS, 24 FPS, or VFR).
         */
        fun resampleSequenceTo30Fps(features: List<FeatureFrame>): List<FeatureFrame> {
            val n = features.size
            if (n < 3) return features
            val dts = LongArray(n - 1)
            var validCount = 0
            for (i in 1 until n) {
                val dt = features[i].timestampMs - features[i - 1].timestampMs
                if (dt in 1L..500L) dts[validCount++] = dt
            }
            if (validCount < 2) return features
            dts.sort(0, validCount)
            val medDtMs = dts[validCount / 2].toFloat()
            val relDev = abs(medDtMs - 33.333332f) / 33.333332f
            if (relDev <= DT_DEVIATION_THRESHOLD) return features

            val startMs = features[0].timestampMs
            val endMs = features[n - 1].timestampMs
            if (endMs <= startMs) return features
            val stepMs = 33.333333333333336
            val estCount = (((endMs - startMs) / stepMs).toInt() + 2).coerceAtMost(24_000)
            val out = ArrayList<FeatureFrame>(estCount)
            var cursor = 0
            var k = 0
            while (out.size < 24_000) {
                val targetMsDouble = startMs + k * stepMs
                if (targetMsDouble > endMs.toDouble() + 1e-3) break
                val targetMs = targetMsDouble.toLong()
                while (cursor + 1 < n && features[cursor + 1].timestampMs < targetMs) {
                    cursor++
                }
                val f0 = features[cursor]
                val f1 = if (cursor + 1 < n) features[cursor + 1] else f0
                val span = (f1.timestampMs - f0.timestampMs).toDouble()
                val alpha = if (span > 1e-3 && span <= 250.0) {
                    ((targetMsDouble - f0.timestampMs.toDouble()) / span).toFloat().coerceIn(0f, 1f)
                } else 0f
                val ch = FloatArray(FeatureFrame.NUM_CHANNELS)
                val s0 = f0.channels
                val s1 = f1.channels
                for (c in 0 until FeatureFrame.NUM_CHANNELS) {
                    val v0 = if (c < s0.size && s0[c].isFinite()) s0[c] else 0f
                    val v1 = if (c < s1.size && s1[c].isFinite()) s1[c] else v0
                    ch[c] = v0 + alpha * (v1 - v0)
                }
                out.add(
                    FeatureFrame(
                        timestampMs = targetMs,
                        channels = ch,
                        torsoScalePx = f0.torsoScalePx + alpha * (f1.torsoScalePx - f0.torsoScalePx),
                        legScalePx = f0.legScalePx + alpha * (f1.legScalePx - f0.legScalePx),
                        meanDistalConf = f0.meanDistalConf + alpha * (f1.meanDistalConf - f0.meanDistalConf),
                        hasWorld3D = f0.hasWorld3D,
                        isFrontFacing = f0.isFrontFacing,
                        ankleJerkNormPerSec3 = f0.ankleJerkNormPerSec3,
                        landingAsymmetryNorm = f0.landingAsymmetryNorm,
                        isTripJerkFlag = f0.isTripJerkFlag || (alpha > 0.5f && f1.isTripJerkFlag),
                        isWalkingStepFlag = f0.isWalkingStepFlag && f1.isWalkingStepFlag,
                        wristZOffsetNorm = f0.wristZOffsetNorm + alpha * (f1.wristZOffsetNorm - f0.wristZOffsetNorm)
                    )
                )
                k++
            }
            return if (out.size >= 3) out else features
        }
    }

    // [v10-M3] Pre-allocated DirectByteBuffers for Zero-GC Rust Jvf8ExtractorState JNI SSoT
    private val jvf8StateBuf: ByteBuffer =
        ByteBuffer.allocateDirect(JumpvexNativeBridge.JVF8_STATE_BYTES).order(ByteOrder.LITTLE_ENDIAN)
    private val jvf8InBuf: ByteBuffer =
        ByteBuffer.allocateDirect(JumpvexNativeBridge.JVF8_IN_BYTES).order(ByteOrder.LITTLE_ENDIAN)
    private val jvf8OutBuf: ByteBuffer =
        ByteBuffer.allocateDirect(JumpvexNativeBridge.JVF8_OUT_BYTES).order(ByteOrder.LITTLE_ENDIAN)

    // Pre-allocated DirectByteBuffers for Zero-GC Rust Halpe26 24-ch JVF8 SSoT (ch12 = 0.0f)
    private val halpe26StateBuf: ByteBuffer? =
        if (useHalpe26) JumpvexNativeBridge.allocateHalpe26StateDirect() else null
    private val halpe26InBuf: ByteBuffer? =
        if (useHalpe26) JumpvexNativeBridge.allocateHalpe26InputDirect() else null
    private val halpe26OutBuf: ByteBuffer? =
        if (useHalpe26) JumpvexNativeBridge.allocateHalpe26OutputDirect() else null

    var lastTorsoScalePx: Float = 120f
        private set
    var lastLegScalePx: Float = 140f
        private set
    var lastHasWorld3D: Boolean = false
        private set
    var lastIsFrontFacing: Boolean = true
        private set
    var lastDtSec: Float = NOMINAL_DT_SEC
        private set
    var hipVelocityNormPerSec: Float = 0f
        private set
    var hipAccelNormPerSec2: Float = 0f
        private set
    var ankleVelocityNormPerSec: Float = 0f
        private set
    var ankleAccelNormPerSec2: Float = 0f
        private set
    var ankleJerkNormPerSec3: Float = 0f
        private set
    var landingAsymmetryNorm: Float = 0f
        private set
    var isTripDetectedByJerk: Boolean = false
        private set
    var isWalkingStepSuspected: Boolean = false
        private set
    var wristZOffsetNorm: Float = 0f
        private set

    private var hasPrevResample = false
    private var prevRawTimestampNs = Long.MIN_VALUE
    private var prevGridTimestampNs = Long.MIN_VALUE
    private val prevChannels = FloatArray(FeatureFrame.NUM_CHANNELS)
    private val resampleScratch = FloatArray(FeatureFrame.NUM_CHANNELS)
    private val resampleTempFrame = FeatureFrame(
        timestampMs = 0L,
        channels = FloatArray(FeatureFrame.NUM_CHANNELS),
        torsoScalePx = 120f,
        legScalePx = 140f,
        meanDistalConf = 0f,
        hasWorld3D = false,
        isFrontFacing = true
    )

    @Synchronized
    fun reset() {
        for (off in 0 until JumpvexNativeBridge.JVF8_STATE_BYTES step 8) {
            jvf8StateBuf.putLong(off, 0L)
        }
        val h26State = halpe26StateBuf
        if (h26State != null) {
            for (off in 0 until JumpvexNativeBridge.HALPE26_STATE_BYTES step 8) {
                h26State.putLong(off, 0L)
            }
        }
        lastTorsoScalePx = 120f
        lastLegScalePx = 140f
        lastHasWorld3D = false
        lastIsFrontFacing = true
        lastDtSec = NOMINAL_DT_SEC
        hipVelocityNormPerSec = 0f
        hipAccelNormPerSec2 = 0f
        ankleVelocityNormPerSec = 0f
        ankleAccelNormPerSec2 = 0f
        ankleJerkNormPerSec3 = 0f
        landingAsymmetryNorm = 0f
        isTripDetectedByJerk = false
        isWalkingStepSuspected = false
        wristZOffsetNorm = 0f
        hasPrevResample = false
        prevRawTimestampNs = Long.MIN_VALUE
        prevGridTimestampNs = Long.MIN_VALUE
        prevChannels.fill(0f)
        resampleScratch.fill(0f)
    }

    private fun makeOwnedChannels(): FloatArray = FloatArray(FeatureFrame.NUM_CHANNELS)

    private fun putHalpe26Point(
        inBuf: ByteBuffer,
        hIdx: Int,
        p: com.jumpropeai.ai.LandmarkPoint?
    ): Int {
        val base = JumpvexNativeBridge.HALPE26_IN_KEYPOINTS_OFFSET + hIdx * 12
        return if (p != null && p.x.isFinite() && p.y.isFinite() && p.confidence.isFinite() && p.confidence > 0f) {
            inBuf.putFloat(base, p.x)
            inBuf.putFloat(base + 4, p.y)
            inBuf.putFloat(base + 8, p.confidence)
            1 shl hIdx
        } else {
            inBuf.putFloat(base, 0f)
            inBuf.putFloat(base + 4, 0f)
            inBuf.putFloat(base + 8, 0f)
            0
        }
    }

    private fun extractHalpe26Locked(
        frame: PoseFrame,
        audioHpssWhipFlux: Float,
        audioLocalMadZ: Float,
        opticalKneeAnkleEnergy: Float,
        timestampNs: Long,
        ch: FloatArray,
        outputFrame: FeatureFrame?
    ): FeatureFrame {
        val stateBuf = halpe26StateBuf
        val inBuf = halpe26InBuf
        val outBuf = halpe26OutBuf
        if (stateBuf == null || inBuf == null || outBuf == null) {
            return if (outputFrame != null) {
                outputFrame.timestampMs = frame.timestampMs
                outputFrame
            } else {
                FeatureFrame(frame.timestampMs, ch, lastTorsoScalePx, lastLegScalePx, 0f, false, lastIsFrontFacing)
            }
        }
        inBuf.putLong(JumpvexNativeBridge.HALPE26_IN_TIMESTAMP_NS_OFFSET, timestampNs)
        inBuf.putInt(JumpvexNativeBridge.HALPE26_IN_IMAGE_WIDTH_OFFSET, frame.imageWidth)
        inBuf.putInt(JumpvexNativeBridge.HALPE26_IN_IMAGE_HEIGHT_OFFSET, frame.imageHeight)
        // Locked empirical contract: enableCh12WristOrbit = false (ch[12] = 0.0f)
        inBuf.putInt(JumpvexNativeBridge.HALPE26_IN_FLAGS_OFFSET, 0)
        inBuf.putFloat(JumpvexNativeBridge.HALPE26_IN_AUDIO_WHIP_OFFSET, audioHpssWhipFlux)
        inBuf.putFloat(JumpvexNativeBridge.HALPE26_IN_AUDIO_MAD_Z_OFFSET, audioLocalMadZ)
        inBuf.putFloat(JumpvexNativeBridge.HALPE26_IN_OPTICAL_ENERGY_OFFSET, opticalKneeAnkleEnergy)
        inBuf.putInt(36, 0)

        val lm = frame.landmarks
        var presentMask = 0
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_NOSE, lm[BodyLandmark.NOSE])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_LEFT_EYE, lm[BodyLandmark.LEFT_EYE])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_RIGHT_EYE, lm[BodyLandmark.RIGHT_EYE])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_LEFT_EAR, lm[BodyLandmark.LEFT_EAR])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_RIGHT_EAR, lm[BodyLandmark.RIGHT_EAR])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_LEFT_SHOULDER, lm[BodyLandmark.LEFT_SHOULDER])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_RIGHT_SHOULDER, lm[BodyLandmark.RIGHT_SHOULDER])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_LEFT_ELBOW, lm[BodyLandmark.LEFT_ELBOW])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_RIGHT_ELBOW, lm[BodyLandmark.RIGHT_ELBOW])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_LEFT_WRIST, lm[BodyLandmark.LEFT_WRIST])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_RIGHT_WRIST, lm[BodyLandmark.RIGHT_WRIST])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_LEFT_HIP, lm[BodyLandmark.LEFT_HIP])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_RIGHT_HIP, lm[BodyLandmark.RIGHT_HIP])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_LEFT_KNEE, lm[BodyLandmark.LEFT_KNEE])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_RIGHT_KNEE, lm[BodyLandmark.RIGHT_KNEE])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_LEFT_ANKLE, lm[BodyLandmark.LEFT_ANKLE])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_RIGHT_ANKLE, lm[BodyLandmark.RIGHT_ANKLE])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_HEAD, lm[BodyLandmark.HEAD])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_NECK, lm[BodyLandmark.NECK])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_HIP_CENTER, lm[BodyLandmark.HIP_CENTER])
        presentMask = presentMask or putHalpe26Point(
            inBuf,
            JumpvexNativeBridge.HALPE26_LEFT_BIG_TOE,
            lm[BodyLandmark.LEFT_BIG_TOE] ?: lm[BodyLandmark.LEFT_FOOT_INDEX]
        )
        presentMask = presentMask or putHalpe26Point(
            inBuf,
            JumpvexNativeBridge.HALPE26_RIGHT_BIG_TOE,
            lm[BodyLandmark.RIGHT_BIG_TOE] ?: lm[BodyLandmark.RIGHT_FOOT_INDEX]
        )
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_LEFT_SMALL_TOE, lm[BodyLandmark.LEFT_SMALL_TOE])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_RIGHT_SMALL_TOE, lm[BodyLandmark.RIGHT_SMALL_TOE])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_LEFT_HEEL, lm[BodyLandmark.LEFT_HEEL])
        presentMask = presentMask or putHalpe26Point(inBuf, JumpvexNativeBridge.HALPE26_RIGHT_HEEL, lm[BodyLandmark.RIGHT_HEEL])
        inBuf.putInt(JumpvexNativeBridge.HALPE26_IN_PRESENT_MASK_OFFSET, presentMask)

        if (!JumpvexNativeBridge.extractHalpe26StepDirect(stateBuf, inBuf, outBuf)) {
            if (outputFrame != null) {
                outputFrame.timestampMs = frame.timestampMs
                outputFrame.torsoScalePx = lastTorsoScalePx
                outputFrame.legScalePx = lastLegScalePx
                outputFrame.meanDistalConf = 0f
                outputFrame.hasWorld3D = false
                outputFrame.isFrontFacing = lastIsFrontFacing
                outputFrame.ankleJerkNormPerSec3 = 0f
                outputFrame.landingAsymmetryNorm = 0f
                outputFrame.isTripJerkFlag = false
                outputFrame.isWalkingStepFlag = false
                outputFrame.wristZOffsetNorm = 0f
                return outputFrame
            }
            return FeatureFrame(
                timestampMs = frame.timestampMs,
                channels = ch,
                torsoScalePx = lastTorsoScalePx,
                legScalePx = lastLegScalePx,
                meanDistalConf = 0f,
                hasWorld3D = false,
                isFrontFacing = lastIsFrontFacing
            )
        }

        for (i in 0 until FeatureFrame.NUM_CHANNELS) {
            ch[i] = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_CHANNELS_OFFSET + i * 4)
        }
        val outScale = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_TORSO_SCALE_OFFSET)
        val outLegScale = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_LEG_SCALE_OFFSET)
        val outMeanDistal = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_MEAN_DISTAL_CONF_OFFSET)
        lastDtSec = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_LAST_DT_SEC_OFFSET)
        hipVelocityNormPerSec = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_HIP_VEL_OFFSET)
        hipAccelNormPerSec2 = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_HIP_ACCEL_OFFSET)
        ankleVelocityNormPerSec = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_ANKLE_VEL_OFFSET)
        ankleAccelNormPerSec2 = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_ANKLE_ACCEL_OFFSET)
        ankleJerkNormPerSec3 = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_ANKLE_JERK_OFFSET)
        landingAsymmetryNorm = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_LANDING_ASYM_OFFSET)
        wristZOffsetNorm = 0f
        val outFlags = outBuf.getInt(JumpvexNativeBridge.HALPE26_OUT_FLAGS_OFFSET)
        val outFront = (outFlags and JumpvexNativeBridge.HALPE26_OUT_FLAG_IS_FRONT_FACING) != 0
        val outTrip = (outFlags and JumpvexNativeBridge.HALPE26_OUT_FLAG_IS_TRIP_JERK) != 0
        val outWalk = (outFlags and JumpvexNativeBridge.HALPE26_OUT_FLAG_IS_WALKING_STEP) != 0

        lastTorsoScalePx = outScale
        lastLegScalePx = outLegScale
        lastHasWorld3D = false
        lastIsFrontFacing = outFront
        isTripDetectedByJerk = outTrip
        isWalkingStepSuspected = outWalk

        if (outputFrame != null) {
            outputFrame.timestampMs = frame.timestampMs
            outputFrame.torsoScalePx = outScale
            outputFrame.legScalePx = outLegScale
            outputFrame.meanDistalConf = outMeanDistal
            outputFrame.hasWorld3D = false
            outputFrame.isFrontFacing = outFront
            outputFrame.ankleJerkNormPerSec3 = ankleJerkNormPerSec3
            outputFrame.landingAsymmetryNorm = landingAsymmetryNorm
            outputFrame.isTripJerkFlag = outTrip
            outputFrame.isWalkingStepFlag = outWalk
            outputFrame.wristZOffsetNorm = 0f
            return outputFrame
        }
        return FeatureFrame(
            timestampMs = frame.timestampMs,
            channels = ch,
            torsoScalePx = outScale,
            legScalePx = outLegScale,
            meanDistalConf = outMeanDistal,
            hasWorld3D = false,
            isFrontFacing = outFront,
            ankleJerkNormPerSec3 = ankleJerkNormPerSec3,
            landingAsymmetryNorm = landingAsymmetryNorm,
            isTripJerkFlag = outTrip,
            isWalkingStepFlag = outWalk,
            wristZOffsetNorm = 0f
        )
    }

    @Synchronized
    fun extract(
        frame: PoseFrame,
        audioHpssWhipFlux: Float = 0f,
        audioLocalMadZ: Float = 0f,
        opticalKneeAnkleEnergy: Float = 0f,
        opticalSubFootRopeEnergy: Float = 0f, // deprecated/unused: ch[19] is now ankleStanceWidthNorm
        timestampNs: Long = frame.timestampMs * 1_000_000L,
        outputChannels: FloatArray? = null,
        outputFrame: FeatureFrame? = null
    ): FeatureFrame {
        require(outputChannels == null || outputChannels.size == FeatureFrame.NUM_CHANNELS)
        require(outputFrame == null || outputChannels == null || outputFrame.channels === outputChannels)
        val ch = outputFrame?.channels ?: outputChannels ?: makeOwnedChannels()
        require(ch.size == FeatureFrame.NUM_CHANNELS)
        ch.fill(0f)
        if (useHalpe26) {
            return extractHalpe26Locked(
                frame = frame,
                audioHpssWhipFlux = audioHpssWhipFlux,
                audioLocalMadZ = audioLocalMadZ,
                opticalKneeAnkleEnergy = opticalKneeAnkleEnergy,
                timestampNs = timestampNs,
                ch = ch,
                outputFrame = outputFrame
            )
        }
        val has3D = frame.capabilities.hasWorld3D

        jvf8InBuf.putLong(JumpvexNativeBridge.JVF8_IN_TIMESTAMP_NS_OFFSET, timestampNs)
        jvf8InBuf.putInt(JumpvexNativeBridge.JVF8_IN_IMAGE_WIDTH_OFFSET, frame.imageWidth)
        jvf8InBuf.putInt(JumpvexNativeBridge.JVF8_IN_IMAGE_HEIGHT_OFFSET, frame.imageHeight)
        val inFlags = (if (has3D) JumpvexNativeBridge.JVF8_IN_FLAG_HAS_WORLD_3D else 0) or
            JumpvexNativeBridge.JVF8_IN_FLAG_Z_IS_TORSO_NORMALIZED
        jvf8InBuf.putInt(JumpvexNativeBridge.JVF8_IN_FLAGS_OFFSET, inFlags)
        jvf8InBuf.putFloat(JumpvexNativeBridge.JVF8_IN_AUDIO_WHIP_OFFSET, audioHpssWhipFlux)
        jvf8InBuf.putFloat(JumpvexNativeBridge.JVF8_IN_AUDIO_MAD_Z_OFFSET, audioLocalMadZ)
        jvf8InBuf.putFloat(JumpvexNativeBridge.JVF8_IN_OPTICAL_ENERGY_OFFSET, opticalKneeAnkleEnergy)

        var presentMask = 0
        for (i in 0 until JumpvexNativeBridge.JVF8_NUM_LANDMARKS) {
            val base = JumpvexNativeBridge.JVF8_IN_LANDMARKS_OFFSET + i * 16
            val p = frame.landmarks[ALL_LANDMARKS[i]]
            if (p != null) {
                presentMask = presentMask or (1 shl i)
                jvf8InBuf.putFloat(base, p.x)
                jvf8InBuf.putFloat(base + 4, p.y)
                jvf8InBuf.putFloat(base + 8, p.torsoNormalizedZ)
                jvf8InBuf.putFloat(base + 12, p.confidence)
            } else {
                jvf8InBuf.putFloat(base, 0f)
                jvf8InBuf.putFloat(base + 4, 0f)
                jvf8InBuf.putFloat(base + 8, 0f)
                jvf8InBuf.putFloat(base + 12, 0f)
            }
        }
        jvf8InBuf.putInt(JumpvexNativeBridge.JVF8_IN_PRESENT_MASK_OFFSET, presentMask)
        jvf8InBuf.putInt(36, 0)

        if (!JumpvexNativeBridge.extractJvf8StepDirect(jvf8StateBuf, jvf8InBuf, jvf8OutBuf)) {
            if (outputFrame != null) {
                outputFrame.timestampMs = frame.timestampMs
                outputFrame.torsoScalePx = lastTorsoScalePx
                outputFrame.legScalePx = lastLegScalePx
                outputFrame.meanDistalConf = 0f
                outputFrame.hasWorld3D = has3D
                outputFrame.isFrontFacing = lastIsFrontFacing
                outputFrame.ankleJerkNormPerSec3 = 0f
                outputFrame.landingAsymmetryNorm = 0f
                outputFrame.isTripJerkFlag = false
                outputFrame.isWalkingStepFlag = false
                outputFrame.wristZOffsetNorm = 0f
                return outputFrame
            }
            return FeatureFrame(
                timestampMs = frame.timestampMs,
                channels = ch,
                torsoScalePx = lastTorsoScalePx,
                legScalePx = lastLegScalePx,
                meanDistalConf = 0f,
                hasWorld3D = has3D,
                isFrontFacing = lastIsFrontFacing
            )
        }

        for (i in 0 until FeatureFrame.NUM_CHANNELS) {
            ch[i] = jvf8OutBuf.getFloat(i * 4)
        }
        val outScale = jvf8OutBuf.getFloat(JumpvexNativeBridge.JVF8_OUT_TORSO_SCALE_OFFSET)
        val outLegScale = jvf8OutBuf.getFloat(JumpvexNativeBridge.JVF8_OUT_LEG_SCALE_OFFSET)
        val outMeanDistal = jvf8OutBuf.getFloat(JumpvexNativeBridge.JVF8_OUT_MEAN_DISTAL_CONF_OFFSET)
        lastDtSec = jvf8OutBuf.getFloat(JumpvexNativeBridge.JVF8_OUT_LAST_DT_SEC_OFFSET)
        hipVelocityNormPerSec = jvf8OutBuf.getFloat(JumpvexNativeBridge.JVF8_OUT_HIP_VEL_OFFSET)
        hipAccelNormPerSec2 = jvf8OutBuf.getFloat(JumpvexNativeBridge.JVF8_OUT_HIP_ACCEL_OFFSET)
        ankleVelocityNormPerSec = jvf8OutBuf.getFloat(JumpvexNativeBridge.JVF8_OUT_ANKLE_VEL_OFFSET)
        ankleAccelNormPerSec2 = jvf8OutBuf.getFloat(JumpvexNativeBridge.JVF8_OUT_ANKLE_ACCEL_OFFSET)
        ankleJerkNormPerSec3 = jvf8OutBuf.getFloat(JumpvexNativeBridge.JVF8_OUT_ANKLE_JERK_OFFSET)
        landingAsymmetryNorm = jvf8OutBuf.getFloat(JumpvexNativeBridge.JVF8_OUT_LANDING_ASYM_OFFSET)
        wristZOffsetNorm = jvf8OutBuf.getFloat(JumpvexNativeBridge.JVF8_OUT_WRIST_Z_OFFSET)
        val outFlags = jvf8OutBuf.getInt(JumpvexNativeBridge.JVF8_OUT_FLAGS_OFFSET)
        val outHas3D = (outFlags and JumpvexNativeBridge.JVF8_OUT_FLAG_HAS_WORLD_3D) != 0
        val outFront = (outFlags and JumpvexNativeBridge.JVF8_OUT_FLAG_IS_FRONT_FACING) != 0
        val outTrip = (outFlags and JumpvexNativeBridge.JVF8_OUT_FLAG_IS_TRIP_JERK) != 0
        val outWalk = (outFlags and JumpvexNativeBridge.JVF8_OUT_FLAG_IS_WALKING_STEP) != 0

        lastTorsoScalePx = outScale
        lastLegScalePx = outLegScale
        lastHasWorld3D = outHas3D
        lastIsFrontFacing = outFront
        isTripDetectedByJerk = outTrip
        isWalkingStepSuspected = outWalk

        if (outputFrame != null) {
            outputFrame.timestampMs = frame.timestampMs
            outputFrame.torsoScalePx = outScale
            outputFrame.legScalePx = outLegScale
            outputFrame.meanDistalConf = outMeanDistal
            outputFrame.hasWorld3D = outHas3D
            outputFrame.isFrontFacing = outFront
            outputFrame.ankleJerkNormPerSec3 = ankleJerkNormPerSec3
            outputFrame.landingAsymmetryNorm = landingAsymmetryNorm
            outputFrame.isTripJerkFlag = outTrip
            outputFrame.isWalkingStepFlag = outWalk
            outputFrame.wristZOffsetNorm = wristZOffsetNorm
            return outputFrame
        }
        return FeatureFrame(
            timestampMs = frame.timestampMs,
            channels = ch,
            torsoScalePx = outScale,
            legScalePx = outLegScale,
            meanDistalConf = outMeanDistal,
            hasWorld3D = outHas3D,
            isFrontFacing = outFront,
            ankleJerkNormPerSec3 = ankleJerkNormPerSec3,
            landingAsymmetryNorm = landingAsymmetryNorm,
            isTripJerkFlag = outTrip,
            isWalkingStepFlag = outWalk,
            wristZOffsetNorm = wristZOffsetNorm
        )
    }

    /**
     * [AI-03] Zero-GC streaming linear resampler onto the fixed 33.333 ms (30 FPS) temporal grid.
     * When actual camera dt deviates > 20% from 33.333 ms (e.g. 20 FPS thermal throttling),
     * linearly interpolates the 24-channel feature vector onto uniform 33.333 ms ticks so
     * JVX9/JVX8/ONNX MS-TCN/BiGRU receptive fields stay time-invariant.
     */
    @Synchronized
    fun extractResampledTo30Fps(
        frame: PoseFrame,
        timestampNs: Long = frame.timestampMs * 1_000_000L,
        audioHpssWhipFlux: Float = 0f,
        audioLocalMadZ: Float = 0f,
        opticalKneeAnkleEnergy: Float = 0f,
        opticalSubFootRopeEnergy: Float = 0f, // deprecated/unused: ch[19] is now ankleStanceWidthNorm
        onGridFrame: (timestampNs: Long, channels: FloatArray) -> Unit
    ): Int {
        val current = extract(
            frame = frame,
            audioHpssWhipFlux = audioHpssWhipFlux,
            audioLocalMadZ = audioLocalMadZ,
            opticalKneeAnkleEnergy = opticalKneeAnkleEnergy,
            opticalSubFootRopeEnergy = opticalSubFootRopeEnergy,
            timestampNs = timestampNs,
            outputFrame = resampleTempFrame
        )
        val ch = current.channels

        if (!hasPrevResample) {
            hasPrevResample = true
            prevRawTimestampNs = timestampNs
            prevGridTimestampNs = timestampNs
            System.arraycopy(ch, 0, prevChannels, 0, FeatureFrame.NUM_CHANNELS)
            onGridFrame(timestampNs, ch)
            return 1
        }

        val dtNs = timestampNs - prevRawTimestampNs
        if (dtNs == 0L) return 0
        if (dtNs < 0L) {
            prevRawTimestampNs = timestampNs
            prevGridTimestampNs = timestampNs
            System.arraycopy(ch, 0, prevChannels, 0, FeatureFrame.NUM_CHANNELS)
            onGridFrame(timestampNs, ch)
            return 1
        }

        val relDev = abs(dtNs - NOMINAL_DT_NS).toFloat() / NOMINAL_DT_NS.toFloat()
        if (relDev <= DT_DEVIATION_THRESHOLD || dtNs > NOMINAL_DT_NS * (MAX_RESAMPLE_STEPS + 1)) {
            prevRawTimestampNs = timestampNs
            prevGridTimestampNs = timestampNs
            System.arraycopy(ch, 0, prevChannels, 0, FeatureFrame.NUM_CHANNELS)
            onGridFrame(timestampNs, ch)
            return 1
        }

        var emitted = 0
        var nextGridNs = prevGridTimestampNs + NOMINAL_DT_NS
        while (nextGridNs <= timestampNs && emitted < MAX_RESAMPLE_STEPS) {
            val alpha = ((nextGridNs - prevRawTimestampNs).toFloat() / dtNs.toFloat()).coerceIn(0f, 1f)
            for (c in 0 until FeatureFrame.NUM_CHANNELS) {
                resampleScratch[c] = prevChannels[c] + alpha * (ch[c] - prevChannels[c])
            }
            onGridFrame(nextGridNs, resampleScratch)
            prevGridTimestampNs = nextGridNs
            nextGridNs += NOMINAL_DT_NS
            emitted++
        }

        prevRawTimestampNs = timestampNs
        System.arraycopy(ch, 0, prevChannels, 0, FeatureFrame.NUM_CHANNELS)
        return emitted
    }
}

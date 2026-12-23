package com.jumpropeai.ai.signal

import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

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
 * AI Engine v20/v21 / [AI-20] - Unified Pure-Kotlin Zero-GC Kinematic Signal Extractor.
 *
 * Replaces legacy duplicated feature extraction across `JumpDetector`, `KineticTrickCoach`,
 * and `NeuralVarEngine`. Applies distal landmark confidence gating (`>= 0.40f`)
 * with Zero-GC pre-allocated dropout pool hold, torso/leg scale normalization, foot-triangle pitch,
 * knee flexion (`delta_theta_knee`), 5-point causal Savitzky-Golay velocity/jerk derivative smoothing,
 * and explicit `hasWorld3D == false` Z-channel masking.
 */
class KinematicSignalExtractor {

    /** Pre-allocated Zero-GC slot eliminating heap `LandmarkPoint` allocations on keypoint dropouts. */
    private class MutableLandmarkSlot(
        var x: Float = 0f,
        var y: Float = 0f,
        var confidence: Float = 0f,
        var torsoNormalizedZ: Float = 0f,
        var zValid: Boolean = false
    )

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
        private const val FOOT_SLOT_L_ANKLE = 0
        private const val FOOT_SLOT_R_ANKLE = 1
        private const val FOOT_SLOT_L_HEEL = 2
        private const val FOOT_SLOT_R_HEEL = 3

        // [AI-20] 5-point causal Savitzky-Golay derivative window size
        private const val SG_WINDOW = 5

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

    private var smTorso = 120f
    private var smLeg = 140f
    private var smHipY = 0f
    private var smShoulderY = 0f
    private var smAnkleY = 0f
    private var prevAnkMidY = Float.NaN
    private var prevHipMidX = Float.NaN
    private var prevHipMidY = Float.NaN
    private var emaHipVy2 = 0f
    private var emaHipVx2 = 0f
    private var hasBaseline = false
    var lastTorsoScalePx: Float = 120f
        private set
    var lastLegScalePx: Float = 140f
        private set
    var lastHasWorld3D: Boolean = false
        private set
    var lastIsFrontFacing: Boolean = true
        private set

    private var lastTimestampNs = Long.MIN_VALUE
    private var prevHipNorm = 0f
    private var prevAnkleNorm = 0f
    private var prevHipVel = 0f
    private var prevAnkleVel = 0f
    private var prevLeftAnkleNorm = 0f
    private var prevRightAnkleNorm = 0f
    private var prevLeftAnkleVel = 0f
    private var prevRightAnkleVel = 0f
    private var prevAnkleAccel = 0f
    private var derivativeFrameCount = 0

    // [AI-20] Pre-allocated 5-point Savitzky-Golay derivative history buffers (Zero-GC)
    private val sgHipHist = FloatArray(SG_WINDOW)
    private val sgAnkHist = FloatArray(SG_WINDOW)
    private val sgLAnkHist = FloatArray(SG_WINDOW)
    private val sgRAnkHist = FloatArray(SG_WINDOW)
    private var sgCount = 0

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

    // [v10-M3] O(1) causal stateful One-Euro Filter per foot slot (JVM fallback matching Rust SSoT)
    private val footXPrev = FloatArray(4)
    private val footDxPrev = FloatArray(4)
    private val footInitialized = BooleanArray(4)

    // [AI-20] Pre-allocated Zero-GC dropout slot pool (eliminates LandmarkPoint heap allocation)
    private val gatedPool = Array(BodyLandmark.entries.size) { MutableLandmarkSlot() }
    private val lastValidY = FloatArray(BodyLandmark.entries.size)
    private val lastValidX = FloatArray(BodyLandmark.entries.size)
    private val lastValidZ = FloatArray(BodyLandmark.entries.size)
    private val lastValidZOk = BooleanArray(BodyLandmark.entries.size)
    private val hasLastValid = BooleanArray(BodyLandmark.entries.size)
    private val dropoutFrames = IntArray(BodyLandmark.entries.size)

    @Synchronized
    fun reset() {
        for (off in 0 until JumpvexNativeBridge.JVF8_STATE_BYTES step 8) {
            jvf8StateBuf.putLong(off, 0L)
        }
        smTorso = 120f
        smLeg = 140f
        smHipY = 0f
        smShoulderY = 0f
        smAnkleY = 0f
        prevAnkMidY = Float.NaN
        prevHipMidX = Float.NaN
        prevHipMidY = Float.NaN
        emaHipVy2 = 0f
        emaHipVx2 = 0f
        hasBaseline = false
        lastTorsoScalePx = 120f
        lastLegScalePx = 140f
        lastHasWorld3D = false
        lastIsFrontFacing = true
        lastTimestampNs = Long.MIN_VALUE
        prevHipNorm = 0f
        prevAnkleNorm = 0f
        prevHipVel = 0f
        prevAnkleVel = 0f
        prevLeftAnkleNorm = 0f
        prevRightAnkleNorm = 0f
        prevLeftAnkleVel = 0f
        prevRightAnkleVel = 0f
        prevAnkleAccel = 0f
        derivativeFrameCount = 0
        sgHipHist.fill(0f)
        sgAnkHist.fill(0f)
        sgLAnkHist.fill(0f)
        sgRAnkHist.fill(0f)
        sgCount = 0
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
        footXPrev.fill(0f)
        footDxPrev.fill(0f)
        footInitialized.fill(false)
        lastValidZOk.fill(false)
        hasLastValid.fill(false)
        dropoutFrames.fill(0)
    }

    private fun makeOwnedChannels(): FloatArray = FloatArray(FeatureFrame.NUM_CHANNELS)

    private fun pushSgHistory(hipVal: Float, ankVal: Float, lAnkVal: Float, rAnkVal: Float) {
        if (sgCount < SG_WINDOW) {
            sgHipHist[sgCount] = hipVal
            sgAnkHist[sgCount] = ankVal
            sgLAnkHist[sgCount] = lAnkVal
            sgRAnkHist[sgCount] = rAnkVal
            sgCount++
        } else {
            for (i in 0 until SG_WINDOW - 1) {
                sgHipHist[i] = sgHipHist[i + 1]
                sgAnkHist[i] = sgAnkHist[i + 1]
                sgLAnkHist[i] = sgLAnkHist[i + 1]
                sgRAnkHist[i] = sgRAnkHist[i + 1]
            }
            sgHipHist[SG_WINDOW - 1] = hipVal
            sgAnkHist[SG_WINDOW - 1] = ankVal
            sgLAnkHist[SG_WINDOW - 1] = lAnkVal
            sgRAnkHist[SG_WINDOW - 1] = rAnkVal
        }
    }

    /**
     * 5-point causal Savitzky-Golay 1st derivative (quadratic fit evaluated at right endpoint u = +2,
     * 0-frame latency): `(26*h[0] - 27*h[1] - 40*h[2] - 13*h[3] + 54*h[4]) / (70 * dtSec)`.
     */
    private fun sgVelocity5(hist: FloatArray, dtSec: Float): Float {
        return (26f * hist[0] - 27f * hist[1] - 40f * hist[2] - 13f * hist[3] + 54f * hist[4]) / (70f * dtSec)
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
        val effH = max(frame.imageHeight, 1).toFloat()
        val has3D = frame.capabilities.hasWorld3D

        if (JumpvexNativeBridge.isAvailable()) {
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

            if (JumpvexNativeBridge.extractJvf8StepDirect(jvf8StateBuf, jvf8InBuf, jvf8OutBuf)) {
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
        }

        val lSh = gated(frame, BodyLandmark.LEFT_SHOULDER, CORE_MIN_CONF)
        val rSh = gated(frame, BodyLandmark.RIGHT_SHOULDER, CORE_MIN_CONF)
        val lHip = gated(frame, BodyLandmark.LEFT_HIP, CORE_MIN_CONF)
        val rHip = gated(frame, BodyLandmark.RIGHT_HIP, CORE_MIN_CONF)
        val lKnee = gated(frame, BodyLandmark.LEFT_KNEE, DISTAL_MIN_CONF)
        val rKnee = gated(frame, BodyLandmark.RIGHT_KNEE, DISTAL_MIN_CONF)
        val lAnk = gated(frame, BodyLandmark.LEFT_ANKLE, DISTAL_MIN_CONF)
        val rAnk = gated(frame, BodyLandmark.RIGHT_ANKLE, DISTAL_MIN_CONF)
        val lHeel = gated(frame, BodyLandmark.LEFT_HEEL, DISTAL_MIN_CONF)
        val rHeel = gated(frame, BodyLandmark.RIGHT_HEEL, DISTAL_MIN_CONF)
        val lToe = gated(frame, BodyLandmark.LEFT_FOOT_INDEX, DISTAL_MIN_CONF)
        val rToe = gated(frame, BodyLandmark.RIGHT_FOOT_INDEX, DISTAL_MIN_CONF)
        val lElbow = gated(frame, BodyLandmark.LEFT_ELBOW, DISTAL_MIN_CONF)
        val rElbow = gated(frame, BodyLandmark.RIGHT_ELBOW, DISTAL_MIN_CONF)
        val lWrist = gated(frame, BodyLandmark.LEFT_WRIST, DISTAL_MIN_CONF)
        val rWrist = gated(frame, BodyLandmark.RIGHT_WRIST, DISTAL_MIN_CONF)

        // [SIG-01] O(1) causal stateful One-Euro Filter on foot keypoints (matching Rust Jvf8ExtractorState)
        val filterDtSec = if (lastTimestampNs != Long.MIN_VALUE) {
            val dtNs = timestampNs - lastTimestampNs
            if (dtNs >= MAX_DERIVATIVE_DT_NS || dtNs <= 0L) {
                footXPrev.fill(0f)
                footDxPrev.fill(0f)
                footInitialized.fill(false)
                if (dtNs >= 2_000_000_000L || dtNs <= 0L) {
                    hasBaseline = false
                }
                prevAnkMidY = Float.NaN
                prevHipMidX = Float.NaN
                prevHipMidY = Float.NaN
                emaHipVx2 = 0f
                emaHipVy2 = 0f
            }
            if (dtNs in 1L until MAX_DERIVATIVE_DT_NS) (dtNs.toDouble() * 1e-9).toFloat() else NOMINAL_DT_SEC
        } else {
            NOMINAL_DT_SEC
        }
        val lAnkY = if (lAnk != null) filterFootY(FOOT_SLOT_L_ANKLE, lAnk.y, filterDtSec) else null
        val rAnkY = if (rAnk != null) filterFootY(FOOT_SLOT_R_ANKLE, rAnk.y, filterDtSec) else null
        val lHeelY = if (lHeel != null) filterFootY(FOOT_SLOT_L_HEEL, lHeel.y, filterDtSec) else null
        val rHeelY = if (rHeel != null) filterFootY(FOOT_SLOT_R_HEEL, rHeel.y, filterDtSec) else null

        val shMidY = avg2(lSh?.y, rSh?.y, effH * 0.30f)
        val hipMidY = avg2(lHip?.y, rHip?.y, shMidY + effH * 0.22f)
        val rawTorso = max(abs(hipMidY - shMidY), PoseFrame.MIN_TORSO_PX)
        val ankMidY = avg2(lAnkY, rAnkY, hipMidY + rawTorso * 1.15f)
        val rawLeg = max(abs(ankMidY - hipMidY), rawTorso * 0.85f)

        if (!hasBaseline) {
            smTorso = rawTorso
            smLeg = rawLeg
            smHipY = hipMidY
            smShoulderY = shMidY
            smAnkleY = ankMidY
            hasBaseline = true
        } else {
            // [AI-21] dtSec-invariant EMA (matches 0.08 / 0.04 at nominal 33.3 ms 30 FPS)
            val aScale = (1.0 - kotlin.math.exp((-filterDtSec / 0.40f).toDouble())).toFloat().coerceIn(0.02f, 0.35f)
            val aBase = (1.0 - kotlin.math.exp((-filterDtSec / 0.80f).toDouble())).toFloat().coerceIn(0.01f, 0.25f)
            smTorso = smTorso * (1f - aScale) + rawTorso * aScale
            smLeg = smLeg * (1f - aScale) + rawLeg * aScale
            // Slow baseline tracker (~0.8-1.2s EMA) so high-frequency jump/sprint AC oscillation is preserved
            smHipY = smHipY * (1f - aBase) + hipMidY * aBase
            smShoulderY = smShoulderY * (1f - aBase) + shMidY * aBase
            smAnkleY = smAnkleY * (1f - aBase) + ankMidY * aBase
        }

        val scale = max(smTorso, PoseFrame.MIN_TORSO_PX)
        val legScale = max(smLeg, PoseFrame.MIN_TORSO_PX)

        // AC-centered vertical signals (negative = upward jump / lift)
        ch[0] = ((smHipY - hipMidY) / scale).coerceIn(-3f, 3f)
        ch[1] = ((smShoulderY - shMidY) / scale).coerceIn(-3f, 3f)
        ch[2] = if (lAnkY != null) ((smAnkleY - lAnkY) / legScale).coerceIn(-3f, 3f) else 0f
        ch[3] = if (rAnkY != null) ((smAnkleY - rAnkY) / legScale).coerceIn(-3f, 3f) else 0f
        ch[4] = if (lAnkY != null && rAnkY != null) ((lAnkY - rAnkY) / legScale).coerceIn(-2.5f, 2.5f) else 0f

        // Knee flexion angles (delta_theta_knee in radians, 0 = straight leg, >0 = bent)
        ch[5] = kneeFlexionRad(lHip, lKnee, lAnk)
        ch[6] = kneeFlexionRad(rHip, rKnee, rAnk)
        ch[7] = if (lKnee != null && rKnee != null) ((lKnee.y - rKnee.y) / legScale).coerceIn(-2.5f, 2.5f) else 0f

        // Foot-triangle pitch (toeY - heelY normalized by scale; detects Heel-Toe & Boxer Step)
        ch[8] = if (lHeelY != null && lToe != null) ((lToe.y - lHeelY) / scale).coerceIn(-1.5f, 1.5f) else 0f
        ch[9] = if (rHeelY != null && rToe != null) ((rToe.y - rHeelY) / scale).coerceIn(-1.5f, 1.5f) else 0f

        // Upper-body wrist geometry (Criss-Cross, Side Swing)
        val shSpan = if (lSh != null && rSh != null) max(abs(lSh.x - rSh.x), scale * 0.25f) else scale * 0.65f
        val shSign = if (lSh != null && rSh != null && lSh.x < rSh.x) 1f else -1f
        ch[10] = if (lWrist != null && rWrist != null) (abs(lWrist.x - rWrist.x) / shSpan).coerceIn(0f, 3.5f) else 1f
        // Signed wrist crossing: < 0 means wrists crossed past midline relative to shoulder orientation
        ch[11] = if (lWrist != null && rWrist != null) (((rWrist.x - lWrist.x) * shSign) / shSpan).coerceIn(-2.5f, 2.5f) else 1f
        // Torso-normalized Z difference (explicitly 0f when hasWorld3D == false or Z is non-finite)
        ch[12] = if (has3D && lWrist != null && rWrist != null && lWrist.zValid && rWrist.zValid) {
            val diffZ = lWrist.torsoNormalizedZ - rWrist.torsoNormalizedZ
            if (diffZ.isFinite()) diffZ.coerceIn(-2.5f, 2.5f) else 0f
        } else 0f

        // Camera yaw estimate & scale
        val yawRatio = if (lSh != null && rSh != null) (abs(lSh.x - rSh.x) / scale).coerceIn(0f, 2.0f) else 0.5f
        ch[13] = yawRatio
        ch[14] = (scale / effH).coerceIn(0.02f, 1.0f)

        // Distal confidence summary (Zero-GC scalar accumulation with NaN guard)
        val rawLa = frame.landmarks[BodyLandmark.LEFT_ANKLE]?.confidence ?: 0f
        val rawRa = frame.landmarks[BodyLandmark.RIGHT_ANKLE]?.confidence ?: 0f
        val rawLw = frame.landmarks[BodyLandmark.LEFT_WRIST]?.confidence ?: 0f
        val rawRw = frame.landmarks[BodyLandmark.RIGHT_WRIST]?.confidence ?: 0f
        val cLa = if (rawLa.isFinite()) rawLa.coerceIn(0f, 1f) else 0f
        val cRa = if (rawRa.isFinite()) rawRa.coerceIn(0f, 1f) else 0f
        val cLw = if (rawLw.isFinite()) rawLw.coerceIn(0f, 1f) else 0f
        val cRw = if (rawRw.isFinite()) rawRw.coerceIn(0f, 1f) else 0f
        val meanDistal = (cLa + cRa + cLw + cRw) * 0.25f
        ch[15] = meanDistal.coerceIn(0f, 1f)

        // Synchronized 200 Hz audio & optical-flow channels
        ch[16] = if (audioHpssWhipFlux.isFinite()) audioHpssWhipFlux.coerceIn(0f, 4f) else 0f
        ch[17] = if (audioLocalMadZ.isFinite()) audioLocalMadZ.coerceIn(-2f, 6f) else 0f
        val proxyCh18 = if (prevAnkMidY.isFinite()) {
            (abs(ankMidY - prevAnkMidY) / (legScale * 0.12f)).coerceIn(0f, 6f)
        } else 0f
        prevAnkMidY = ankMidY
        ch[18] = if (opticalKneeAnkleEnergy.isFinite() && opticalKneeAnkleEnergy > 0f) {
            opticalKneeAnkleEnergy.coerceIn(0f, 6f)
        } else {
            proxyCh18
        }
        // ch19 (`ankleStanceWidthNorm`): pure 2D horizontal ankle spread normalized by torso scale [0..6]
        ch[19] = if (lAnk != null && rAnk != null && lAnk.x.isFinite() && rAnk.x.isFinite() && scale > 1e-4f) {
            val rawStance = abs(lAnk.x - rAnk.x) / scale
            if (rawStance.isFinite()) rawStance.coerceIn(0f, 6f) else 0f
        } else {
            0f
        }
        // Pure 2D vertical wrist geometry (100% ML Kit Live & MediaPipe Studio parity, zero 3D Z dependency)
        if (lWrist != null && rWrist != null) {
            val midRel = (hipMidY - 0.5f * (lWrist.y + rWrist.y)) / scale
            val diffY = (lWrist.y - rWrist.y) / scale
            ch[20] = if (midRel.isFinite()) midRel.coerceIn(-2.5f, 3.0f) else 0f
            ch[21] = if (diffY.isFinite()) diffY.coerceIn(-3.0f, 3.0f) else 0f
        } else if (lWrist != null || rWrist != null) {
            val wSingle = lWrist ?: rWrist!!
            val midRel = (hipMidY - wSingle.y) / scale
            ch[20] = if (midRel.isFinite()) midRel.coerceIn(-2.5f, 3.0f) else 0f
            ch[21] = 0f
        } else {
            ch[20] = 0f
            ch[21] = 0f
        }
        // ch22 (`comVertKeRatio`): dt-invariant pure 2D vertical-to-total hip KE ratio [0..1] (tau=0.2498s -> 0.125 @ 30 FPS)
        // ch23 (`elbowRelShoulderY`): pure 2D mean elbow vertical drop below shoulder normalized by torso scale [-2.0..2.5]
        val hipMidX = when {
            lHip != null && rHip != null -> 0.5f * (lHip.x + rHip.x)
            lHip != null -> lHip.x
            rHip != null -> rHip.x
            else -> Float.NaN
        }
        if (hipMidX.isFinite() && hipMidY.isFinite() && prevHipMidX.isFinite() && prevHipMidY.isFinite()) {
            val dxHip = (hipMidX - prevHipMidX) / scale
            val dyHip = (hipMidY - prevHipMidY) / scale
            if (dxHip.isFinite() && dyHip.isFinite()) {
                val aKe = (1.0 - kotlin.math.exp((-filterDtSec.toDouble() / 0.2498))).toFloat().coerceIn(0.01f, 0.90f)
                emaHipVx2 = emaHipVx2 * (1f - aKe) + (dxHip * dxHip) * aKe
                emaHipVy2 = emaHipVy2 * (1f - aKe) + (dyHip * dyHip) * aKe
                val keRatio = emaHipVy2 / (emaHipVy2 + emaHipVx2 + 1e-6f)
                ch[22] = if (keRatio.isFinite()) keRatio.coerceIn(0f, 1.0f) else 0f
            } else {
                ch[22] = 0f
            }
        } else {
            ch[22] = 0f
        }
        if (hipMidX.isFinite() && hipMidY.isFinite()) {
            prevHipMidX = hipMidX
            prevHipMidY = hipMidY
        }
        val dElbL = if (lElbow != null && lSh != null) {
            (lElbow.y - lSh.y) / scale
        } else Float.NaN
        val dElbR = if (rElbow != null && rSh != null) {
            (rElbow.y - rSh.y) / scale
        } else Float.NaN
        val elbowRelSh = when {
            dElbL.isFinite() && dElbR.isFinite() -> 0.5f * (dElbL + dElbR)
            dElbL.isFinite() -> dElbL
            dElbR.isFinite() -> dElbR
            else -> 0f
        }
        ch[23] = if (elbowRelSh.isFinite()) elbowRelSh.coerceIn(-2.0f, 2.5f) else 0f
        lastTorsoScalePx = scale
        lastLegScalePx = legScale
        lastHasWorld3D = has3D
        lastIsFrontFacing = yawRatio >= 0.34f

        // [AI-03], [CAM-02] & [AI-20] 5-point Savitzky-Golay velocity/acceleration/ankle jerk (Zero-GC)
        val ankMidNorm = 0.5f * (ch[2] + ch[3])
        var tripFlag = false
        var walkFlag = false
        val ankDiff = abs(ch[2] - ch[3])
        var asym = if (ankDiff.isFinite()) ankDiff.coerceIn(0f, 5f) else 0f

        if (lastTimestampNs != Long.MIN_VALUE) {
            val dtNs = timestampNs - lastTimestampNs
            if (dtNs in 1L until MAX_DERIVATIVE_DT_NS) {
                val dtSec = (dtNs.toDouble() * 1e-9).toFloat()
                pushSgHistory(ch[0], ankMidNorm, ch[2], ch[3])
                val useSg = sgCount >= SG_WINDOW && dtSec in 0.015f..0.080f
                val rawHipVel = if (useSg) sgVelocity5(sgHipHist, dtSec) else (ch[0] - prevHipNorm) / dtSec
                val rawAnkVel = if (useSg) sgVelocity5(sgAnkHist, dtSec) else (ankMidNorm - prevAnkleNorm) / dtSec
                val rawLAnkVel = if (useSg) sgVelocity5(sgLAnkHist, dtSec) else (ch[2] - prevLeftAnkleNorm) / dtSec
                val rawRAnkVel = if (useSg) sgVelocity5(sgRAnkHist, dtSec) else (ch[3] - prevRightAnkleNorm) / dtSec
                val hipVel = if (rawHipVel.isFinite()) rawHipVel else 0f
                val ankVel = if (rawAnkVel.isFinite()) rawAnkVel else 0f
                val lAnkVel = if (rawLAnkVel.isFinite()) rawLAnkVel else 0f
                val rAnkVel = if (rawRAnkVel.isFinite()) rawRAnkVel else 0f

                val rawHipAccel = (hipVel - prevHipVel) / dtSec
                val rawAnkAccel = (ankVel - prevAnkleVel) / dtSec
                val hipAccel = if (rawHipAccel.isFinite()) rawHipAccel else 0f
                val ankAccel = if (rawAnkAccel.isFinite()) rawAnkAccel else 0f

                val rawJerk = if (derivativeFrameCount >= 1) (ankAccel - prevAnkleAccel) / dtSec else 0f
                val safeJerk = if (rawJerk.isFinite()) rawJerk.coerceIn(-MAX_JERK_ABS, MAX_JERK_ABS) else 0f
                val rawAsym = ankDiff + abs(lAnkVel - rAnkVel) * 0.05f
                asym = if (rawAsym.isFinite()) rawAsym.coerceIn(0f, 5f) else 0f

                hipVelocityNormPerSec = hipVel
                ankleVelocityNormPerSec = ankVel
                hipAccelNormPerSec2 = hipAccel
                ankleAccelNormPerSec2 = ankAccel
                ankleJerkNormPerSec3 = safeJerk
                landingAsymmetryNorm = asym

                tripFlag = (abs(safeJerk) >= TRIP_JERK_THRESHOLD && asym >= TRIP_ASYMMETRY_THRESHOLD) ||
                    (abs(safeJerk) >= TRIP_CATASTROPHIC_JERK_THRESHOLD && ankAccel <= TRIP_CATASTROPHIC_ACCEL_MAX)

                walkFlag = !tripFlag &&
                    ankDiff >= WALKING_ANKLE_ASYM_MIN &&
                    ch[0] < WALKING_MAX_HIP_LIFT &&
                    abs(hipVel) < WALKING_MAX_HIP_VEL &&
                    min(ch[2], ch[3]) <= WALKING_PLANTED_ANKLE_MAX &&
                    abs(ankVel) < WALKING_MAX_ANKLE_VEL

                prevHipVel = hipVel
                prevAnkleVel = ankVel
                prevLeftAnkleVel = lAnkVel
                prevRightAnkleVel = rAnkVel
                prevAnkleAccel = ankAccel
                derivativeFrameCount++
                lastDtSec = dtSec
            } else {
                hipVelocityNormPerSec = 0f
                hipAccelNormPerSec2 = 0f
                ankleVelocityNormPerSec = 0f
                ankleAccelNormPerSec2 = 0f
                ankleJerkNormPerSec3 = 0f
                asym = 0f
                landingAsymmetryNorm = 0f
                prevHipVel = 0f
                prevAnkleVel = 0f
                prevLeftAnkleVel = 0f
                prevRightAnkleVel = 0f
                prevAnkleAccel = 0f
                derivativeFrameCount = 0
                sgCount = 0
                pushSgHistory(ch[0], ankMidNorm, ch[2], ch[3])
            }
        } else {
            ankleJerkNormPerSec3 = 0f
            landingAsymmetryNorm = asym
            derivativeFrameCount = 0
            sgCount = 0
            pushSgHistory(ch[0], ankMidNorm, ch[2], ch[3])
        }
        isTripDetectedByJerk = tripFlag
        isWalkingStepSuspected = walkFlag

        val rawWristZOffset = if (has3D && lWrist != null && rWrist != null && lWrist.zValid && rWrist.zValid) {
            val lHipZ = if (lHip != null && lHip.zValid) lHip.torsoNormalizedZ else null
            val rHipZ = if (rHip != null && rHip.zValid) rHip.torsoNormalizedZ else null
            val hipMidZ = avg2(lHipZ, rHipZ, 0f)
            val behindHipZ = max(lWrist.torsoNormalizedZ - hipMidZ, rWrist.torsoNormalizedZ - hipMidZ)
            if (behindHipZ.isFinite()) behindHipZ.coerceIn(-2.5f, 2.5f) else 0f
        } else {
            0f
        }
        wristZOffsetNorm = rawWristZOffset

        lastTimestampNs = timestampNs
        prevHipNorm = ch[0]
        prevAnkleNorm = ankMidNorm
        prevLeftAnkleNorm = ch[2]
        prevRightAnkleNorm = ch[3]

        if (outputFrame != null) {
            outputFrame.timestampMs = frame.timestampMs
            outputFrame.torsoScalePx = scale
            outputFrame.legScalePx = legScale
            outputFrame.meanDistalConf = meanDistal
            outputFrame.hasWorld3D = has3D
            outputFrame.isFrontFacing = yawRatio >= 0.34f
            outputFrame.ankleJerkNormPerSec3 = ankleJerkNormPerSec3
            outputFrame.landingAsymmetryNorm = landingAsymmetryNorm
            outputFrame.isTripJerkFlag = tripFlag
            outputFrame.isWalkingStepFlag = walkFlag
            outputFrame.wristZOffsetNorm = rawWristZOffset
            return outputFrame
        }
        return FeatureFrame(
            timestampMs = frame.timestampMs,
            channels = ch,
            torsoScalePx = scale,
            legScalePx = legScale,
            meanDistalConf = meanDistal,
            hasWorld3D = has3D,
            isFrontFacing = yawRatio >= 0.34f,
            ankleJerkNormPerSec3 = ankleJerkNormPerSec3,
            landingAsymmetryNorm = landingAsymmetryNorm,
            isTripJerkFlag = tripFlag,
            isWalkingStepFlag = walkFlag,
            wristZOffsetNorm = rawWristZOffset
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

    private fun gated(frame: PoseFrame, lm: BodyLandmark, minConf: Float): MutableLandmarkSlot? {
        val idx = lm.ordinal
        val slot = gatedPool[idx]
        val p = frame.landmarks[lm]
        if (p != null && p.confidence >= minConf && p.x.isFinite() && p.y.isFinite()) {
            val zOk = p.torsoNormalizedZ.isFinite()
            val safeZ = if (zOk) p.torsoNormalizedZ else 0f
            lastValidX[idx] = p.x
            lastValidY[idx] = p.y
            lastValidZ[idx] = safeZ
            lastValidZOk[idx] = zOk
            hasLastValid[idx] = true
            dropoutFrames[idx] = 0
            slot.x = p.x
            slot.y = p.y
            slot.confidence = p.confidence
            slot.torsoNormalizedZ = safeZ
            slot.zValid = zOk
            return slot
        }
        // [AI-20] Zero-GC single-frame dropout hold using pre-allocated slot pool
        if (hasLastValid[idx] && dropoutFrames[idx] < 2) {
            dropoutFrames[idx]++
            slot.x = lastValidX[idx]
            slot.y = lastValidY[idx]
            slot.confidence = minConf
            slot.torsoNormalizedZ = lastValidZ[idx]
            slot.zValid = lastValidZOk[idx]
            return slot
        }
        return null
    }

    private fun avg2(a: Float?, b: Float?, fallback: Float): Float = when {
        a != null && b != null -> 0.5f * (a + b)
        a != null -> a
        b != null -> b
        else -> fallback
    }

    private fun kneeFlexionRad(hip: MutableLandmarkSlot?, knee: MutableLandmarkSlot?, ankle: MutableLandmarkSlot?): Float {
        if (hip == null || knee == null || ankle == null) return 0f
        val ax = hip.x - knee.x
        val ay = hip.y - knee.y
        val bx = ankle.x - knee.x
        val by = ankle.y - knee.y
        val mag = hypot(ax.toDouble(), ay.toDouble()) * hypot(bx.toDouble(), by.toDouble())
        if (mag < 1e-4) return 0f
        val cosTheta = ((ax * bx + ay * by) / mag).coerceIn(-1.0, 1.0)
        val innerAngle = acos(cosTheta).toFloat()
        // Convert interior angle (pi = straight) to flexion (0 = straight, >0 = bent)
        return (Math.PI.toFloat() - innerAngle).coerceIn(0f, 2.6f)
    }

    private fun filterFootY(slot: Int, rawY: Float, dtSec: Float): Float {
        if (!rawY.isFinite()) return 0f
        val safeY = if (abs(rawY) < 1e-12f) 0f else rawY
        val safeDt = if (dtSec.isFinite() && dtSec > 1e-6f) dtSec else NOMINAL_DT_SEC
        if (!footInitialized[slot]) {
            footXPrev[slot] = safeY
            footDxPrev[slot] = 0f
            footInitialized[slot] = true
            return safeY
        }
        val tau = (2.0 * Math.PI).toFloat()
        val rD = tau * ONE_EURO_D_CUTOFF * safeDt
        val aD = rD / (rD + 1.0f)
        val dx = (safeY - footXPrev[slot]) / safeDt
        val edxRaw = aD * dx + (1.0f - aD) * footDxPrev[slot]
        val edx = if (abs(edxRaw) < 1e-12f) 0f else edxRaw
        val cutoff = ONE_EURO_MIN_CUTOFF + ONE_EURO_BETA * abs(edx)
        val rX = tau * cutoff * safeDt
        val aX = rX / (rX + 1.0f)
        val xHatRaw = aX * safeY + (1.0f - aX) * footXPrev[slot]
        val xHat = if (abs(xHatRaw) < 1e-12f) 0f else xHatRaw
        return if (xHat.isFinite() && edx.isFinite()) {
            footXPrev[slot] = xHat
            footDxPrev[slot] = edx
            xHat
        } else {
            footXPrev[slot]
        }
    }
}

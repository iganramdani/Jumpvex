package com.jumpropeai.video

import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.media.AudioFormat
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Looper
import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.pose.FrameInput
import com.jumpropeai.ai.pose.GateDecision
import com.jumpropeai.ai.pose.IdleFrameGate
import com.jumpropeai.ai.pose.NativeRuntimeGuard
import com.jumpropeai.ai.pose.PoseCapabilities
import com.jumpropeai.ai.pose.PoseProvider
import com.jumpropeai.ai.pose.PoseStrideInterpolator
import com.jumpropeai.ai.pose.ProBiomechanicalPoseLock
import com.jumpropeai.ai.pose.RtmPoseOnnxProvider
import com.jumpropeai.ai.AcousticFingerprint
import com.jumpropeai.ai.FusionEngine
import com.jumpropeai.ai.JumpDetector
import com.jumpropeai.ai.JumpStyle
import com.jumpropeai.ai.KineticMove
import com.jumpropeai.ai.KineticTrickCoach
import com.jumpropeai.ai.NeuralFramePrediction
import com.jumpropeai.ai.NeuralVarEngine
import com.jumpropeai.ai.OpticalRopeSignal
import com.jumpropeai.ai.OpticalRopeTracker
import com.jumpropeai.ai.PlyometricAnalyzer
import com.jumpropeai.ai.PlyometricSnapshot
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.RichTelemetrySeries
import com.jumpropeai.ai.RopeAngularVelocityEngine
import com.jumpropeai.ai.decoder.RopeToLandingEstimator
import com.jumpropeai.ai.decoder.StandardSkipDecoder
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.signal.KinematicSignalExtractor
import com.jumpropeai.ai.signal.PhysicalScaleCalibrator
import com.jumpropeai.ai.temporal.LiveTemporalLoader
import com.jumpropeai.ai.temporal.MiniVarCacheStore
import com.jumpropeai.ai.temporal.MiniVarDecisionGate
import com.jumpropeai.ai.temporal.MiniVarEvidenceCollector
import com.jumpropeai.ai.temporal.MiniVarOnnxRunner
import com.jumpropeai.ai.temporal.MiniVarSummary
import com.jumpropeai.ai.temporal.ModelCalibrationMeta
import com.jumpropeai.ai.temporal.StudioOnnxTemporalCore
import com.jumpropeai.ai.temporal.TemporalCore
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.ai.trick.TrickClassifier
import com.jumpropeai.audio.BeatSyncEngine
import com.jumpropeai.audio.FluxSample
import com.jumpropeai.audio.NeuralAudioRopeIsolator
import com.jumpropeai.audio.StftAudioEngine
import com.jumpropeai.debug.DevBlackBox
import com.jumpropeai.debug.SessionDiagnosticLogger
import com.jumpropeai.metrics.MetricsTracker
import com.jumpropeai.metrics.RopeType
import com.jumpropeai.nativebridge.JumpvexNativeBridge
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Locale
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

private data class ChunkFrameRecord(
    val poseFrame: PoseFrame,
    val ropeSignal: OpticalRopeSignal?,
    val dsW: Int,
    val dsH: Int,
    val currentMs: Long,
    val prevProcMs: Long,
    val isHeartbeat: Boolean,
    val halpe26KeypointsXyc: FloatArray? = null,
    val halpe26PresentMask: Int = 0
)

private data class ChunkWorkResult(
    val frames: ArrayList<ChunkFrameRecord>,
    val decodedFrames: Int,
    val skippedIdle: Int,
    val inferredFrames: Int,
    val sumPoseMs: Float,
    val lastFrameMs: Long,
    val previewBitmap: Bitmap?
)

enum class StudioPrecisionTier(val label: String, val badge: String) {
    HEAVY_VAR("Pro Precision (Ref Mode)", "Pro Precision (Ref Mode)"),
    FAST_HYBRID("Quick Scan (Battery Saver)", "Quick Scan (Battery Saver)")
}

enum class VideoStudioMode(val label: String) {
    AUTO_HYBRID("Auto Hybrid"),
    FREESTYLE_TRICKS("Freestyle"),
    SHUFFLE_FOOTWORK("Shuffle")
}

data class VideoTelemetryEvent(
    val timestampMs: Long,
    val jumpNumber: Int,
    val currentRpm: Int,
    val currentStreak: Int,
    val move: KineticMove,
    val calories: Double,
    val flightMs: Long = 0L
)

data class VideoAnalysisProgress(
    val stage: String,
    val fraction: Float,
    val currentJumps: Int,
    val currentTimeMs: Long = 0L,
    val durationMs: Long = 0L,
    val currentRpm: Int = 0,
    val estimatedCalories: Double = 0.0,
    val currentStreak: Int = 0,
    val isAirborne: Boolean = false,
    val style: JumpStyle = JumpStyle.REGULAR,
    val currentMove: KineticMove = KineticMove.REGULAR,
    val detectedBpm: Int = 0,
    val beatSyncScore: Int = 0,
    val fingerprint: AcousticFingerprint = AcousticFingerprint(),
    val previewBitmap: Bitmap? = null,
    val latestPose: PoseFrame? = null
)

data class VideoAnalysisResult(
    val fileName: String,
    val durationMs: Long,
    val jumpCount: Int,
    val averageRpm: Int,
    val peakRpm: Int,
    val estimatedCalories: Double,
    val bestStreak: Int,
    val trips: Int,
    val pllBridged: Int,
    val style: JumpStyle,
    val fingerprint: AcousticFingerprint,
    val hadAudioTrack: Boolean,
    val finalPreviewBitmap: Bitmap? = null,
    val sourceUri: Uri? = null,
    val formScore: Int = 0,
    val formTip: String = "",
    val detectedBpm: Int = 0,
    val beatSyncScore: Int = 0,
    val comboCount: Int = 0,
    val moveCounts: Map<KineticMove, Int> = emptyMap(),
    val telemetryEvents: List<VideoTelemetryEvent> = emptyList(),
    val telemetrySeries: RichTelemetrySeries = RichTelemetrySeries(),
    val plyometrics: PlyometricSnapshot = PlyometricSnapshot(),
    val poseFrames: List<PoseFrame> = emptyList(),
    val featureFrames: List<FeatureFrame> = emptyList(),
    val studioMode: VideoStudioMode = VideoStudioMode.AUTO_HYBRID,
    val precisionTier: StudioPrecisionTier = StudioPrecisionTier.HEAVY_VAR,
    val visualPassTimestampsMs: LongArray = LongArray(0),
    val highlightStartMs: Long = 0L,
    val highlightEndMs: Long = 0L,
    val highlightSummary: String = "",
    val savedDebugLogPath: String? = null,
    val debugLogFile: File? = null,
    val miniVar: MiniVarSummary = MiniVarSummary()
)

/**
 * Computes a zero-accuracy-loss integer NV21 downsample factor targeting `shortSide >= 360` /
 * `maxSide <= 640` (`step = 3` -> `360x640` on 1080p, `step = 2` -> `360x640` on 720p,
 * `step = 1` on `<= 480p`). Matches Live Camera resolution so Halpe26 RTMPose-t `192x256`
 * person ROI avoids upscaling and `OpticalRopeTracker` receives crisp sub-foot luma.
 */
internal fun computeNv21DownsampleStep(width: Int, height: Int): Int {
    val shortSide = minOf(width, height)
    if (shortSide <= 480) return 1
    val maxSide = maxOf(width, height)
    return maxOf(1, (maxSide + 639) / 640)
}

/**
 * Downsample step for Heavy VAR ("Pro Precision") targeting `360x640` (`step = 3` on 1080p,
 * `step = 2` on 720p, `step = 1` on `<= 480p`) to feed Halpe26 RTMPose-t `192x256` ROI and
 * `OpticalRopeTracker` sub-foot luma at full Live-Camera fidelity.
 */
internal fun computeHeavyDownsampleStep(imgW: Int, imgH: Int): Int =
    computeNv21DownsampleStep(imgW, imgH)

internal fun computeDownsampledEvenDims(width: Int, height: Int): Triple<Int, Int, Int> {
    val step = computeNv21DownsampleStep(width, height)
    val outW = ((width / step) and 1.inv()).coerceAtLeast(2)
    val outH = ((height / step) and 1.inv()).coerceAtLeast(2)
    return Triple(step, outW, outH)
}

/**
 * [SIG-11] Topology-aware ONNX Runtime intra-op thread count.
 * Caps big.LITTLE mid-range SoCs (e.g. Helio G85 2xA75 + 6xA55, <= 8 cores, < 8 GB RAM)
 * to 2 threads so ORT stays on the big-core cluster without cross-cluster futex stalls.
 */
internal fun computeTopologyAwareOrtThreads(
    availableProcessors: Int = Runtime.getRuntime().availableProcessors(),
    totalRamMb: Long = 4_096L
): Int = when {
    availableProcessors <= 4 -> 1
    availableProcessors <= 8 && totalRamMb < 8_000L -> 2
    availableProcessors >= 8 && totalRamMb >= 8_000L -> 4
    else -> 2
}

/**
 * Caps parallel Studio Turbo workers to 1 when the device reaches
 * `PowerManager.THERMAL_STATUS_SEVERE` (4) or higher to prevent sustained thermal throttling.
 */
internal fun computeThermalCappedWorkers(plannedWorkers: Int, thermalStatus: Int): Int {
    val safePlanned = plannedWorkers.coerceAtLeast(1)
    return if (thermalStatus >= android.os.PowerManager.THERMAL_STATUS_SEVERE) 1 else safePlanned
}

private class TopologyAwareOnnxRunner(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    val inputChannels: Int,
    val intraOpThreads: Int,
    val schemaHashHex: String
) : AutoCloseable {
    private val sessionLock = Any()

    @Volatile
    var isClosed: Boolean = false
        private set

    fun matchesSchemaHash(expectedSchemaHex: String?): Boolean {
        if (isClosed) return false
        return StudioOnnxTemporalCore.validateSchemaHash(
            modelInChannels = inputChannels,
            expectedSchemaHex = expectedSchemaHex,
            requireHashFor24Ch = true
        ) == null
    }

    @Volatile
    var lastGlobalGateProb: Float? = null
        private set

    fun analyzeSequence(features: List<FeatureFrame>): List<TemporalOutput> {
        lastGlobalGateProb = null
        val n = features.size
        if (n == 0 || isClosed) return emptyList()
        val cIn = if (inputChannels > 0) inputChannels else FeatureFrame.NUM_CHANNELS
        val cOut = TemporalOutput.NUM_OUTPUTS
        val chunkFrames = StudioOnnxTemporalCore.DEFAULT_CHUNK_FRAMES
        val overlapFrames = StudioOnnxTemporalCore.DEFAULT_OVERLAP_FRAMES
        val accum = Array(n) { FloatArray(cOut) }
        val channelWeights = Array(n) { FloatArray(cOut) }
        val maxChunkLen = min(n, chunkFrames)
        val flat = FloatArray(maxChunkLen * cIn)

        val step = chunkFrames - 2 * overlapFrames
        var gateProbWeightedSum = 0.0
        var gateProbWeightTotal = 0L
        var start = 0
        while (start < n) {
            val end = min(n, start + chunkFrames)
            val len = end - start
            for (i in 0 until len) {
                val src = features[start + i].channels
                val copyLen = min(src.size, cIn)
                val maskLegacyCh19 = cIn == FeatureFrame.LEGACY_V18_NUM_CHANNELS && src.size >= FeatureFrame.NUM_CHANNELS
                val rowOff = i * cIn
                for (c in 0 until copyLen) {
                    // Do not leak 24-ch JVF8 ch[19] (ankleStanceWidthNorm) into legacy 20-ch opticalSubFootRopeEnergy slot.
                    val v = if (maskLegacyCh19 && c == 19) 0f else src[c]
                    flat[rowOff + c] = if (v.isFinite()) v else 0f
                }
                if (copyLen < cIn) {
                    java.util.Arrays.fill(flat, rowOff + copyLen, rowOff + cIn, 0f)
                }
            }

            val shape = longArrayOf(1L, len.toLong(), cIn.toLong())
            val closedMidRun = synchronized(sessionLock) {
                if (isClosed) {
                    true
                } else {
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(flat, 0, len * cIn), shape).use { tensor ->
                        session.run(mapOf("features" to tensor)).use { results ->
                            val outTensor = results[0] as OnnxTensor
                            val outShape = outTensor.info?.shape
                            require(
                                outShape != null &&
                                    outShape.size == 3 &&
                                    outShape[0] == 1L &&
                                    outShape[1] == len.toLong() &&
                                    outShape[2] == cOut.toLong()
                            ) {
                                "Unexpected ONNX output tensor shape: ${outShape?.contentToString()} (expected [1, $len, $cOut])"
                            }
                            val outBuf = outTensor.floatBuffer
                            require(outBuf != null && outBuf.remaining() >= len * cOut) {
                                "ONNX output buffer underflow: remaining=${outBuf?.remaining() ?: -1}, expected>=${len * cOut}"
                            }
                            for (i in 0 until len) {
                                val globalIdx = start + i
                                val wLeft = if (start > 0 && i < overlapFrames) {
                                    (i + 1).toFloat() / (overlapFrames + 1).toFloat()
                                } else 1f
                                val wRight = if (end < n && i >= len - overlapFrames) {
                                    (len - i).toFloat() / (overlapFrames + 1).toFloat()
                                } else 1f
                                val w = min(wLeft, wRight)
                                if (w.isFinite() && w > 0f) {
                                    val dst = accum[globalIdx]
                                    val dstW = channelWeights[globalIdx]
                                    val base = i * cOut
                                    for (k in 0 until cOut) {
                                        val v = outBuf.get(base + k)
                                        if (v.isFinite()) {
                                            dst[k] += v * w
                                            dstW[k] += w
                                        }
                                    }
                                }
                            }
                            if (results.size() >= 2) {
                                val gateTensor = results[1] as? OnnxTensor
                                val gateBuf = gateTensor?.floatBuffer
                                if (gateBuf != null && gateBuf.remaining() >= 1) {
                                    val gp = gateBuf.get(0)
                                    if (gp.isFinite()) {
                                        val clamped = gp.coerceIn(0f, 1f)
                                        gateProbWeightedSum += clamped.toDouble() * len.toDouble()
                                        gateProbWeightTotal += len.toLong()
                                    }
                                }
                            }
                        }
                    }
                    false
                }
            }
            if (closedMidRun) return emptyList()
            if (end == n) break
            start += step
        }

        val outputs = ArrayList<TemporalOutput>(n)
        for (i in 0 until n) {
            val row = accum[i]
            val wRow = channelWeights[i]
            for (k in 0 until cOut) {
                row[k] = if (wRow[k] > 1e-6f) row[k] / wRow[k] else 0f
            }
            outputs.add(TemporalOutput.fromRawOutputs(features[i].timestampMs, row, isDegraded = false))
        }
        lastGlobalGateProb = StudioOnnxTemporalCore.aggregateChunkGateProb(gateProbWeightedSum, gateProbWeightTotal)
        return outputs
    }

    override fun close() {
        synchronized(sessionLock) {
            if (isClosed) return
            isClosed = true
            runCatching { session.close() }
        }
    }
}

/**
 * Dual-Tier Hardware-Accelerated Video Studio & Neural VAR Analyzer (AI Engine v17):
 * - `HEAVY_VAR`: ML Kit Accurate Heavy 33-Landmark Pose + Rotation-Aware Sub-Foot Visual Rope Tracker
 *   + Harmonic-Percussive 200 Hz Audio Isolator + Bidirectional Temporal Neural VAR (`var_bitemporal_v7.jvxmodel`).
 * - `FAST_HYBRID`: ML Kit Fast Stream Pose + Causal TCN (`live_causal_tcn_v7.jvxmodel`) for rapid batch queues.
 */
class VideoJumpAnalyzer(private val context: Context) {

    private val onnxLock = Any()

    @Volatile
    private var reusableOnnxCore: StudioOnnxTemporalCore? = null

    @Volatile
    private var reusableTopologyOnnx: TopologyAwareOnnxRunner? = null

    private fun acquireTopologyAwareOnnxRunner(
        calibMeta: ModelCalibrationMeta,
        intraOpThreads: Int
    ): TopologyAwareOnnxRunner? {
        synchronized(onnxLock) {
            val existing = reusableTopologyOnnx
            if (existing != null && !existing.isClosed &&
                existing.intraOpThreads == intraOpThreads &&
                existing.matchesSchemaHash(calibMeta.channelSchemaSha256)
            ) {
                return existing
            }
            existing?.let { runCatching { it.close() } }
            reusableTopologyOnnx = null

            val created = listOf("studio_ensemble_v20.onnx", "studio_temporal_v20.onnx", "studio_temporal_v18.onnx").firstNotNullOfOrNull { modelName ->
                runCatching {
                    val bytes = context.assets.open("models/$modelName").use { it.readBytes() }
                    val env = OrtEnvironment.getEnvironment()
                    val session = OrtSession.SessionOptions().use { opts ->
                        opts.setIntraOpNumThreads(intraOpThreads.coerceIn(1, 4))
                        opts.setInterOpNumThreads(1)
                        opts.setMemoryPatternOptimization(true)
                        opts.setCPUArenaAllocator(false)
                        env.createSession(bytes, opts)
                    }
                    val modelInCh = (session.inputInfo["features"]?.info as? TensorInfo)?.shape?.getOrNull(2)?.toInt() ?: -1
                    val schemaErr = if (modelInCh <= 0) {
                        "invalid_input_channels"
                    } else {
                        StudioOnnxTemporalCore.validateSchemaHash(
                            modelInChannels = modelInCh,
                            expectedSchemaHex = calibMeta.channelSchemaSha256,
                            requireHashFor24Ch = true
                        )
                    }
                    if (schemaErr != null) {
                        runCatching { session.close() }
                        null
                    } else {
                        val hashHex = if (modelInCh == FeatureFrame.LEGACY_V18_NUM_CHANNELS) {
                            StudioOnnxTemporalCore.LEGACY_V18_SCHEMA_HASH_HEX
                        } else {
                            StudioOnnxTemporalCore.CANONICAL_SCHEMA_HASH_HEX
                        }
                        TopologyAwareOnnxRunner(env, session, modelInCh, intraOpThreads, hashHex)
                    }
                }.getOrNull()
            }
            if (created != null) {
                reusableTopologyOnnx = created
            }
            return created
        }
    }

    private fun acquireReusableOnnxCore(calibMeta: ModelCalibrationMeta): StudioOnnxTemporalCore? {
        synchronized(onnxLock) {
            val existing = reusableOnnxCore
            if (existing != null && !existing.isClosed && existing.loadStatus.loaded &&
                existing.matchesSchemaHash(calibMeta.channelSchemaSha256)
            ) {
                return existing
            }
            existing?.let { runCatching { it.close() } }
            reusableOnnxCore = null
            val created = listOf("studio_ensemble_v20.onnx", "studio_temporal_v20.onnx", "studio_temporal_v18.onnx").firstNotNullOfOrNull { modelName ->
                runCatching {
                    context.assets.open("models/$modelName").use { stream ->
                        StudioOnnxTemporalCore.fromStreamWithMeta(
                            stream = stream,
                            calibrationMeta = calibMeta,
                            modelId = modelName,
                            failLoudOnError = false
                        )
                    }
                }.getOrNull()?.let { candidate ->
                    if (candidate.loadStatus.loaded && candidate.matchesSchemaHash(calibMeta.channelSchemaSha256)) {
                        candidate
                    } else {
                        runCatching { candidate.close() }
                        null
                    }
                }
            }
            return if (created != null && created.loadStatus.loaded) {
                reusableOnnxCore = created
                created
            } else {
                runCatching { created?.close() }
                null
            }
        }
    }

    private val sessionReleaseExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "Jumpvex-StudioRelease").apply { isDaemon = true }
    }

    private fun isMainThread(): Boolean {
        return runCatching {
            val mainLooper = Looper.getMainLooper()
            mainLooper != null && Looper.myLooper() === mainLooper
        }.getOrDefault(false)
    }

    private fun releaseStudioSessionBlocking() {
        NativeRuntimeGuard.withNativeLock("STUDIO_ONNX_CLOSE") {
            synchronized(onnxLock) {
                runCatching { reusableTopologyOnnx?.close() }
                reusableTopologyOnnx = null
                runCatching { reusableOnnxCore?.close() }
                reusableOnnxCore = null
            }
        }
    }

    /**
     * [SIG-07] Releases the cached Studio OrtSession when Video Studio closes or ViewModel is cleared.
     * Offloads the native lock to a background daemon thread when invoked from the Main thread to
     * prevent >5s ANRs while STUDIO_POSE_TURBO is winding down.
     */
    fun releaseStudioSession() {
        if (isMainThread()) {
            runCatching { sessionReleaseExecutor.execute { releaseStudioSessionBlocking() } }
        } else {
            releaseStudioSessionBlocking()
        }
    }

    /**
     * [P2-06] Releases cached Studio ORT sessions and shuts down the background release executor
     * when the owning ViewModel is cleared.
     */
    fun shutdown() {
        releaseStudioSession()
        runCatching { sessionReleaseExecutor.shutdown() }
    }

    /**
     * [SIG-07] Persists extracted 24-channel feature telemetry alongside a recorded video file
     * so Studio can load `.jvxsidecar` features without re-running pose extraction.
     * Skips writing if [fingerprint] is unpopulated so orphan sidecars that can never hit are never created.
     */
    fun saveLiveSidecar(
        videoFileName: String,
        features: List<FeatureFrame>,
        fingerprint: VideoContentFingerprint = VideoContentFingerprint(),
        pipelineFingerprint: Long = 0L
    ): Boolean {
        if (features.isEmpty() || !fingerprint.isPopulated) return false
        val sidecarDir = File(context.cacheDir, "sidecars")
        val sidecarFile = SidecarTelemetryCache.sidecarFileForVideo(sidecarDir, videoFileName)
        return SidecarTelemetryCache.writeSidecar(
            targetFile = sidecarFile,
            features = features,
            fingerprint = fingerprint,
            pipelineFingerprint = pipelineFingerprint
        )
    }

    private fun computeStudioPipelineFingerprint(
        hasHalpe26Model: Boolean,
        useHeavyVar: Boolean
    ): Long {
        val modelAssetName = if (hasHalpe26Model) RtmPoseOnnxProvider.HALPE26_MODEL_FILENAME else "legacy_pose"
        val modelSizeBytes = if (hasHalpe26Model) {
            runCatching {
                val appCtx = context.applicationContext ?: context
                val filesModel = File(appCtx.filesDir, "models/$modelAssetName")
                if (filesModel.exists() && filesModel.length() > 0L) {
                    filesModel.length()
                } else {
                    appCtx.assets.openFd("models/$modelAssetName").use { it.length.coerceAtLeast(0L) }
                }
            }.getOrDefault(0L)
        } else {
            0L
        }
        return SidecarTelemetryCache.computePipelineFingerprint(
            poseBackendName = if (hasHalpe26Model) "RTMPOSE_T_HALPE26_ONNX_SIMCC" else "LEGACY_POSE",
            modelAssetName = modelAssetName,
            modelAssetSizeBytes = modelSizeBytes,
            isHalpe26Pipeline = hasHalpe26Model,
            enableCh12WristOrbit = false,
            ref2Version = MiniVarCacheStore.ACTIVE_REF2_VERSION,
            cEyesFormulaVersion = MiniVarCacheStore.ACTIVE_CEYES_FORMULA_VERSION,
            analysisModeTag = if (useHeavyVar) "HEAVY_VAR_SSOT" else "FAST_HYBRID_SSOT",
            downsamplePolicyTag = "360x640"
        )
    }

    private fun extractHalpe26FeatureFrame(
        timestampMs: Long,
        imageWidth: Int,
        imageHeight: Int,
        keypointsXyc: FloatArray,
        presentMask: Int,
        audioHpssWhipFlux: Float,
        audioLocalMadZ: Float,
        opticalKneeAnkleEnergy: Float,
        stateBuf: ByteBuffer,
        inBuf: ByteBuffer,
        outBuf: ByteBuffer
    ): FeatureFrame {
        inBuf.putLong(JumpvexNativeBridge.HALPE26_IN_TIMESTAMP_NS_OFFSET, timestampMs * 1_000_000L)
        inBuf.putInt(JumpvexNativeBridge.HALPE26_IN_IMAGE_WIDTH_OFFSET, imageWidth)
        inBuf.putInt(JumpvexNativeBridge.HALPE26_IN_IMAGE_HEIGHT_OFFSET, imageHeight)
        // Locked empirical contract: enableCh12WristOrbit = false (ch[12] = 0.0f)
        inBuf.putInt(JumpvexNativeBridge.HALPE26_IN_FLAGS_OFFSET, 0)
        inBuf.putFloat(JumpvexNativeBridge.HALPE26_IN_AUDIO_WHIP_OFFSET, audioHpssWhipFlux)
        inBuf.putFloat(JumpvexNativeBridge.HALPE26_IN_AUDIO_MAD_Z_OFFSET, audioLocalMadZ)
        inBuf.putFloat(JumpvexNativeBridge.HALPE26_IN_OPTICAL_ENERGY_OFFSET, opticalKneeAnkleEnergy)
        inBuf.putInt(JumpvexNativeBridge.HALPE26_IN_PRESENT_MASK_OFFSET, presentMask)
        inBuf.putInt(36, 0)
        val kpCount = JumpvexNativeBridge.HALPE26_NUM_KEYPOINTS
        val hasEnough = keypointsXyc.size >= JumpvexNativeBridge.POSE_ROI_KEYPOINTS_FLOATS
        for (k in 0 until kpCount) {
            val bOff = JumpvexNativeBridge.HALPE26_IN_KEYPOINTS_OFFSET + k * 12
            if (hasEnough) {
                val fOff = k * 3
                inBuf.putFloat(bOff, keypointsXyc[fOff])
                inBuf.putFloat(bOff + 4, keypointsXyc[fOff + 1])
                inBuf.putFloat(bOff + 8, keypointsXyc[fOff + 2])
            } else {
                inBuf.putFloat(bOff, 0f)
                inBuf.putFloat(bOff + 4, 0f)
                inBuf.putFloat(bOff + 8, 0f)
            }
        }
        val ch = FloatArray(FeatureFrame.NUM_CHANNELS)
        if (!JumpvexNativeBridge.extractHalpe26StepDirect(stateBuf, inBuf, outBuf)) {
            return FeatureFrame(
                timestampMs = timestampMs,
                channels = ch,
                torsoScalePx = 120f,
                legScalePx = 140f,
                meanDistalConf = 0f,
                hasWorld3D = false,
                isFrontFacing = true
            )
        }
        for (i in 0 until FeatureFrame.NUM_CHANNELS) {
            ch[i] = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_CHANNELS_OFFSET + i * 4)
        }
        val outFlags = outBuf.getInt(JumpvexNativeBridge.HALPE26_OUT_FLAGS_OFFSET)
        return FeatureFrame(
            timestampMs = timestampMs,
            channels = ch,
            torsoScalePx = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_TORSO_SCALE_OFFSET),
            legScalePx = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_LEG_SCALE_OFFSET),
            meanDistalConf = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_MEAN_DISTAL_CONF_OFFSET),
            hasWorld3D = false,
            isFrontFacing = (outFlags and JumpvexNativeBridge.HALPE26_OUT_FLAG_IS_FRONT_FACING) != 0,
            ankleJerkNormPerSec3 = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_ANKLE_JERK_OFFSET),
            landingAsymmetryNorm = outBuf.getFloat(JumpvexNativeBridge.HALPE26_OUT_LANDING_ASYM_OFFSET),
            isTripJerkFlag = (outFlags and JumpvexNativeBridge.HALPE26_OUT_FLAG_IS_TRIP_JERK) != 0,
            isWalkingStepFlag = (outFlags and JumpvexNativeBridge.HALPE26_OUT_FLAG_IS_WALKING_STEP) != 0,
            wristZOffsetNorm = 0f
        )
    }

    suspend fun analyzeVideo(
        uri: Uri,
        fileName: String,
        enableDebugLog: Boolean = true,
        isShuffleMode: Boolean = false,
        studioMode: VideoStudioMode = if (isShuffleMode) VideoStudioMode.SHUFFLE_FOOTWORK else VideoStudioMode.AUTO_HYBRID,
        precisionTier: StudioPrecisionTier = StudioPrecisionTier.HEAVY_VAR,
        userWeightKg: Double = 65.0,
        ropeType: RopeType = RopeType.SPEED_CABLE,
        proPrecisionEnabled: Boolean = false,
        flipTtaEnabled: Boolean = false,
        onProgress: (VideoAnalysisProgress) -> Unit
    ): VideoAnalysisResult = withContext(Dispatchers.Default) {
        val effectiveShuffle = isShuffleMode || studioMode == VideoStudioMode.SHUFFLE_FOOTWORK
        val useHeavyVar = precisionTier == StudioPrecisionTier.HEAVY_VAR
        if (DevBlackBox.isEnabled) {
            DevBlackBox.logQuick(
                pipe = "STUDIO",
                event = "analysis_start",
                k1 = "file", v1 = fileName,
                k2 = "tier", v2 = precisionTier.name,
                k3 = "mode", v3 = studioMode.name,
                urgentFlush = true
            )
        }
        onProgress(
            VideoAnalysisProgress(
                stage = if (useHeavyVar) {
                    "Preparing Pro Precision..."
                } else {
                    "Preparing Quick Scan..."
                },
                fraction = 0.05f,
                currentJumps = 0
            )
        )

        // 1. Launch O(1)-RAM Streaming 200 Hz Audio Decode + bounded 16 kHz Mini-VAR capture IN PARALLEL!
        val miniVarPcmCap = MiniVarEvidenceCollector.AUDIO_SR * 18 // <= 18s (~1.1 MB transient)
        var miniVarPcmBuf: FloatArray? = FloatArray(miniVarPcmCap)
        var miniVarPcmLen = 0
        var miniVarPcmPhase = 0.0
        var miniVarLpfSr = 0
        var miniVarLpfB0 = 1f
        var miniVarLpfB1 = 0f
        var miniVarLpfB2 = 0f
        var miniVarLpfA1 = 0f
        var miniVarLpfA2 = 0f
        var miniVarLpfX1 = 0f
        var miniVarLpfX2 = 0f
        var miniVarLpfY1 = 0f
        var miniVarLpfY2 = 0f
        var miniVarFilteredScratch = FloatArray(0)
        val audioFlux200Deferred = async(Dispatchers.Default) {
            decodeVideoAudioStreamingToFlux(uri, highRes200Hz = true) { chunk, len, srcSr ->
                val dst = miniVarPcmBuf ?: return@decodeVideoAudioStreamingToFlux
                if (miniVarPcmLen >= miniVarPcmCap || len <= 0 || srcSr <= 0) return@decodeVideoAudioStreamingToFlux
                val src: FloatArray = if (srcSr > MiniVarEvidenceCollector.AUDIO_SR) {
                    if (miniVarLpfSr != srcSr) {
                        miniVarLpfSr = srcSr
                        // 2-pole Butterworth anti-aliasing LPF at 7.2 kHz (< 8 kHz Nyquist @ 16 kHz)
                        val cutoffHz = (MiniVarEvidenceCollector.AUDIO_SR * 0.45).coerceAtMost(srcSr * 0.45)
                        val k = kotlin.math.tan(Math.PI * cutoffHz / srcSr.toDouble())
                        val norm = 1.0 / (1.0 + kotlin.math.sqrt(2.0) * k + k * k)
                        miniVarLpfB0 = (k * k * norm).toFloat()
                        miniVarLpfB1 = (2.0 * k * k * norm).toFloat()
                        miniVarLpfB2 = miniVarLpfB0
                        miniVarLpfA1 = (2.0 * (k * k - 1.0) * norm).toFloat()
                        miniVarLpfA2 = ((1.0 - kotlin.math.sqrt(2.0) * k + k * k) * norm).toFloat()
                        miniVarLpfX1 = 0f
                        miniVarLpfX2 = 0f
                        miniVarLpfY1 = 0f
                        miniVarLpfY2 = 0f
                    }
                    if (miniVarFilteredScratch.size < len) {
                        miniVarFilteredScratch = FloatArray(len)
                    }
                    var x1 = miniVarLpfX1
                    var x2 = miniVarLpfX2
                    var y1 = miniVarLpfY1
                    var y2 = miniVarLpfY2
                    for (i in 0 until len) {
                        val x0 = chunk[i]
                        val rawY = miniVarLpfB0 * x0 + miniVarLpfB1 * x1 + miniVarLpfB2 * x2 -
                            miniVarLpfA1 * y1 - miniVarLpfA2 * y2
                        val y0 = if (rawY.isFinite() && kotlin.math.abs(rawY) >= 1e-12f) rawY else 0f
                        miniVarFilteredScratch[i] = y0
                        x2 = x1
                        x1 = x0
                        y2 = y1
                        y1 = y0
                    }
                    miniVarLpfX1 = x1
                    miniVarLpfX2 = x2
                    miniVarLpfY1 = y1
                    miniVarLpfY2 = y2
                    miniVarFilteredScratch
                } else {
                    chunk
                }
                val step = srcSr.toDouble() / MiniVarEvidenceCollector.AUDIO_SR.toDouble()
                var pos = miniVarPcmPhase
                while (pos < len && miniVarPcmLen < miniVarPcmCap) {
                    val idx = pos.toInt()
                    val frac = (pos - idx).toFloat()
                    val s0 = src[idx]
                    val s1 = if (idx + 1 < len) src[idx + 1] else s0
                    dst[miniVarPcmLen++] = s0 + (s1 - s0) * frac
                    pos += step
                }
                miniVarPcmPhase = pos - len
            }
        }
        var audioFlux200Hz: List<FluxSample> = emptyList()
        var audioFlux100Hz: List<FluxSample> = emptyList()
        var hadAudio = false
        var audioResolved = false
        var miniVarAudioFed = false

        suspend fun ensureAudioReady() {
            if (audioResolved) return
            audioFlux200Hz = audioFlux200Deferred.await()
            audioFlux100Hz = if (audioFlux200Hz.isEmpty()) {
                emptyList()
            } else {
                ArrayList<FluxSample>((audioFlux200Hz.size + 1) / 2).also { list ->
                    for (i in audioFlux200Hz.indices step 2) list.add(audioFlux200Hz[i])
                }
            }
            hadAudio = audioFlux100Hz.size >= 20
            audioResolved = true
        }

        val wallStartNs = System.nanoTime()
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        var poseProvider: PoseProvider? = null
        var usedSidecarFastPath = false
        var resolvedCaps = PoseCapabilities(
            hasFootTriangle = true,
            hasWorld3D = false,
            maxFpsTarget = 60,
            backendName = "RTMPOSE_T_HALPE26_ONNX_SIMCC"
        )
        val totalRamMb = runCatching {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            val mi = ActivityManager.MemoryInfo()
            am?.getMemoryInfo(mi)
            mi.totalMem / (1024L * 1024L)
        }.getOrDefault(4_096L)
        val ortIntraThreads = computeTopologyAwareOrtThreads(
            availableProcessors = Runtime.getRuntime().availableProcessors(),
            totalRamMb = totalRamMb
        )

        val jumpDetector = JumpDetector()
        val fusionEngine = FusionEngine()
        val kineticTrickCoach = KineticTrickCoach()
        val opticalRopeTracker = OpticalRopeTracker()
        val liveJvx8Core: TemporalCore = LiveTemporalLoader.loadBestLiveCore(
            openAsset = { path -> runCatching { context.assets.open(path) }.getOrNull() },
            failLoudOnError = false
        )
        val trickClassifierV18 = TrickClassifier()
        val plyometricAnalyzer = PlyometricAnalyzer()
        val beatSyncEngine = BeatSyncEngine()
        val metricsTracker = MetricsTracker(userWeightKg = userWeightKg).apply {
            updateAthleteProfile(userWeightKg, ropeType)
        }
        var videoLogger: SessionDiagnosticLogger? = null
        val jumpTimestamps = ArrayList<Long>(512)
        val visualPassTimestamps = ArrayList<Long>(512)
        val telemetryEvents = ArrayList<VideoTelemetryEvent>(512)
        val collectedPoses = ArrayList<PoseFrame>(1024)
        val collectedFeatures = ArrayList<FeatureFrame>(1024)
        val collectedAudioWhip = ArrayList<Float>(1024)
        var lastDisplayedBitmap: Bitmap? = null
        val previewBitmaps = arrayOfNulls<Bitmap>(2)
        var analysisSucceeded = false
        var worker0StillRunning = false
        var telemetryCapReached = false
        val maxCollectedFrames = 18_000

        var totalDecodedFrames = 0
        var pass0SkippedFrames = 0
        var poseInferredFrames = 0
        var sumPoseMs = 0f
        var sourceFps = 30f
        var poseStrided = false

        try {
            extractor.setDataSource(context, uri, null)
            var videoTrackIndex = -1
            var videoFormat: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("video/")) {
                    videoTrackIndex = i
                    videoFormat = fmt
                    break
                }
            }
            if (videoTrackIndex < 0 || videoFormat == null) {
                throw IllegalArgumentException("Video track not found in file")
            }

            extractor.selectTrack(videoTrackIndex)
            val mime = videoFormat.getString(MediaFormat.KEY_MIME)
                ?: throw IllegalArgumentException("Video track missing MIME type")
            val durationMs = if (videoFormat.containsKey(MediaFormat.KEY_DURATION)) {
                (videoFormat.getLong(MediaFormat.KEY_DURATION) / 1000L).coerceAtLeast(1000L)
            } else {
                10_000L
            }
            val rotationDegrees = if (videoFormat.containsKey(MediaFormat.KEY_ROTATION)) {
                ((videoFormat.getInteger(MediaFormat.KEY_ROTATION) % 360) + 360) % 360
            } else {
                0
            }
            if (videoFormat.containsKey(MediaFormat.KEY_FRAME_RATE)) {
                val fmtFps = runCatching { videoFormat.getInteger(MediaFormat.KEY_FRAME_RATE).toFloat() }
                    .getOrElse { runCatching { videoFormat.getFloat(MediaFormat.KEY_FRAME_RATE) }.getOrDefault(30f) }
                if (fmtFps in 10f..120f) sourceFps = fmtFps
            }

            metricsTracker.start(0L)
            var lastFrameMs = 0L

            val sidecarDir = File(context.cacheDir, "sidecars")
            val sidecarFile = SidecarTelemetryCache.sidecarFileForVideo(sidecarDir, fileName)
            val poseCacheFile = SidecarPoseCache.poseFileForVideo(sidecarDir, fileName)
            val miniVarCacheFile = MiniVarCacheStore.cacheFileForVideo(sidecarDir, fileName)
            val miniVarCollector = MiniVarEvidenceCollector(videoDurationMs = durationMs)
            var miniVarSummary = MiniVarSummary()
            val videoFingerprint = SidecarTelemetryCache.computeFingerprint(context, uri, durationMs)
            val hasHalpe26Model = RtmPoseOnnxProvider.hasHalpe26Asset(context)
            var isHalpe26Pipeline = false
            val studioPipelineFingerprint = computeStudioPipelineFingerprint(
                hasHalpe26Model = hasHalpe26Model,
                useHeavyVar = useHeavyVar
            )
            val cachedSidecar = if (!effectiveShuffle && !proPrecisionEnabled && !flipTtaEnabled) {
                SidecarTelemetryCache.readSidecarMapped(
                    sidecarFile = sidecarFile,
                    expectedFingerprint = videoFingerprint,
                    expectedPipelineFingerprint = studioPipelineFingerprint
                )
            } else {
                null
            }
            val cachedPoses = if (cachedSidecar != null && cachedSidecar.features.isNotEmpty()) {
                SidecarPoseCache.read(
                    file = poseCacheFile,
                    expectedFingerprint = videoFingerprint,
                    expectedPipelineFingerprint = studioPipelineFingerprint
                )
            } else {
                null
            }

            val hasMiniVarModels = MiniVarOnnxRunner.hasAnyModelAsset(context)
            val miniVarCacheReady = !hasMiniVarModels ||
                MiniVarCacheStore.isValidForFingerprint(miniVarCacheFile, expectedFingerprint = videoFingerprint)
            val sidecarHit = cachedSidecar != null && cachedSidecar.features.isNotEmpty() &&
                cachedPoses != null && cachedPoses.isNotEmpty() &&
                miniVarCacheReady
            if (DevBlackBox.isEnabled) {
                DevBlackBox.log(
                    pipe = "STORAGE",
                    event = "sidecar_cache",
                    details = mapOf(
                        "hit" to sidecarHit,
                        "feat" to (cachedSidecar?.features?.size ?: 0),
                        "poses" to (cachedPoses?.size ?: 0),
                        "mvCacheReady" to miniVarCacheReady
                    )
                )
            }
            val calibMeta = runCatching {
                context.assets.open("models/model_meta.json").use { ModelCalibrationMeta.fromStream(it) }
            }.getOrDefault(ModelCalibrationMeta())
            val activeW = calibMeta.activeWeight.let { if (it.isFinite()) it.coerceIn(0f, 1f) else 0.55f }
            val baseW = 1f - activeW

            if (cachedSidecar != null && cachedSidecar.features.isNotEmpty() &&
                cachedPoses != null && cachedPoses.isNotEmpty() &&
                miniVarCacheReady
            ) {
                usedSidecarFastPath = true
                isHalpe26Pipeline = hasHalpe26Model
                collectedFeatures.addAll(cachedSidecar.features)
                collectedPoses.addAll(cachedPoses)
                lastFrameMs = cachedSidecar.features.last().timestampMs
                resolvedCaps = PoseCapabilities(
                    hasFootTriangle = true,
                    hasWorld3D = (cachedSidecar.flags and SidecarTelemetryCache.FLAG_HAS_WORLD_3D) != 0,
                    maxFpsTarget = 60,
                    backendName = "SIDECAR_CACHE_FASTPATH"
                )
                videoLogger = if (enableDebugLog) {
                    SessionDiagnosticLogger().also {
                        it.startSession(
                            context = context,
                            modeLabel = "Video Studio (${studioMode.label} • ${precisionTier.label})",
                            sensorLabel = resolvedCaps.backendName,
                            filePrefix = "Video_${fileName.substringBeforeLast('.')}"
                        )
                    }
                } else {
                    null
                }
                onProgress(
                    VideoAnalysisProgress(
                        stage = "Loaded Cached Telemetry (Fast-Path)...",
                        fraction = 0.72f,
                        currentJumps = 0,
                        currentTimeMs = durationMs,
                        durationMs = durationMs
                    )
                )
                // Resolve audio before replaying pose kinematics so FusionEngine & KineticTrickCoach have audioFlux100Hz
                ensureAudioReady()
                // Replay lightweight pose kinematics (< 8 ms) to restore plyometrics, fusion style/fingerprint, trick labels & markers
                for (pf in collectedPoses) {
                    val det = jumpDetector.processFrame(pf, isCountingActive = true)
                    plyometricAnalyzer.processPoseFrame(
                        timestampMs = pf.timestampMs,
                        isAirborne = det.isAirborne,
                        poseFrame = pf
                    )
                    val cand = det.candidate
                    var accepted = false
                    if (cand != null) {
                        val decision = fusionEngine.evaluateCandidate(
                            candidate = cand,
                            audioHistory = audioFlux100Hz,
                            useAudioFusion = hadAudio
                        )
                        accepted = decision.acceptedJumps > 0
                    }
                    val coachRes = kineticTrickCoach.processFrame(
                        frame = pf,
                        isAirborne = det.isAirborne,
                        jumpAccepted = accepted,
                        jumpAmplitude = cand?.amplitude ?: 0f,
                        audioHistory = audioFlux100Hz,
                        isShuffleMode = false,
                        jumpPeakTimeMs = cand?.peakTimeMs ?: pf.timestampMs,
                        visualRopePassesInFlight = 0
                    )
                    if (accepted && cand != null) {
                        val evMs = max(cand.peakTimeMs + 65L, (jumpTimestamps.lastOrNull() ?: -1L) + 1L)
                        metricsTracker.recordJump(evMs)
                        jumpTimestamps.add(evMs)
                        telemetryEvents.add(
                            VideoTelemetryEvent(
                                timestampMs = evMs,
                                jumpNumber = metricsTracker.jumpCount,
                                currentRpm = metricsTracker.getCurrentRpm(evMs),
                                currentStreak = metricsTracker.getActiveStreak(evMs),
                                move = coachRes.currentMove,
                                calories = metricsTracker.estimatedCalories
                            )
                        )
                    }
                }
                lastDisplayedBitmap = try {
                    val retriever = MediaMetadataRetriever()
                    try {
                        retriever.setDataSource(context, uri)
                        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
                            retriever.getScaledFrameAtTime(
                                0L,
                                MediaMetadataRetriever.OPTION_CLOSEST_SYNC,
                                420,
                                420
                            )
                        } else {
                            val raw = retriever.getFrameAtTime(0L, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                            if (raw != null && max(raw.width, raw.height) > 420) {
                                val scale = 420f / max(raw.width, raw.height).toFloat()
                                val scaled = Bitmap.createScaledBitmap(
                                    raw,
                                    (raw.width * scale).roundToInt().coerceAtLeast(1),
                                    (raw.height * scale).roundToInt().coerceAtLeast(1),
                                    true
                                )
                                if (scaled !== raw) raw.recycle()
                                scaled
                            } else {
                                raw
                            }
                        }
                    } finally {
                        runCatching { retriever.release() }
                    }
                } catch (_: Throwable) {
                    null
                }
            } else {
            // Enforce strict Helio G85 RAM mutual exclusion: close cached OrtSession before pose provider init.
            releaseStudioSession()
            val rtmPoseProvider = RtmPoseOnnxProvider(
                context = context,
                flipTtaEnabled = flipTtaEnabled,
                intraOpThreads = ortIntraThreads.coerceIn(1, 2)
            )
            isHalpe26Pipeline = rtmPoseProvider.isAvailable() && rtmPoseProvider.isHalpe26Mode
            val signalExtractorV18 = KinematicSignalExtractor(useHalpe26 = isHalpe26Pipeline)
            val activePoseProvider: PoseProvider = rtmPoseProvider.also {
                poseProvider = it
            }
            val halpe26StateBuf = if (isHalpe26Pipeline) JumpvexNativeBridge.allocateHalpe26StateDirect() else null
            val halpe26InBuf = if (isHalpe26Pipeline) JumpvexNativeBridge.allocateHalpe26InputDirect() else null
            val halpe26OutBuf = if (isHalpe26Pipeline) JumpvexNativeBridge.allocateHalpe26OutputDirect() else null
            val halpe26DropoutScratch = if (isHalpe26Pipeline) {
                FloatArray(JumpvexNativeBridge.POSE_ROI_KEYPOINTS_FLOATS)
            } else {
                null
            }
            resolvedCaps = activePoseProvider.capabilities
            videoLogger = if (enableDebugLog) {
                SessionDiagnosticLogger().also {
                    it.startSession(
                        context = context,
                        modeLabel = "Video Studio (${studioMode.label} • ${precisionTier.label})",
                        sensorLabel = activePoseProvider.capabilities.backendName,
                        filePrefix = "Video_${fileName.substringBeforeLast('.')}"
                    )
                }
            } else {
                null
            }

            videoFormat.setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
            )

            val primaryCodec = MediaCodec.createDecoderByType(mime)
            codec = primaryCodec
            primaryCodec.configure(videoFormat, null, null, 0)
            primaryCodec.start()

            val minFrameStepMs = StudioTurboPolicy.computeTargetMinFrameStepMs(studioMode)
            val effectiveInputFps = minOf(sourceFps, 1000f / minFrameStepMs.toFloat())
            val isRotated90or270 = rotationDegrees == 90 || rotationDegrees == 270
            val rawPlannedTurboWorkers = run {
                val adaptive = StudioTurboPolicy.computeAdaptiveCpuWorkers(
                    availableProcessors = Runtime.getRuntime().availableProcessors(),
                    totalRamMb = totalRamMb,
                    durationMs = durationMs,
                    isCpuFallback = true
                )
                // Cap isolated RTMPose ONNX workers to <= 2 within Helio G85 4 GB RAM budget
                adaptive.coerceAtMost(2)
            }
            val memGuardedWorkers = if (rawPlannedTurboWorkers >= 2) {
                val am = context.getSystemService(android.content.Context.ACTIVITY_SERVICE) as? android.app.ActivityManager
                val liveMem = android.app.ActivityManager.MemoryInfo()
                if (am != null) am.getMemoryInfo(liveMem)
                val availMb = liveMem.availMem / (1024L * 1024L)
                // Guard 4 GB devices against spawning parallel Pose + MediaCodec arenas under tight RAM
                if (am != null && (liveMem.lowMemory || availMb < 1_000L)) 1 else rawPlannedTurboWorkers
            } else {
                rawPlannedTurboWorkers
            }
            val currentThermalStatus = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.Q) {
                runCatching {
                    val pm = context.getSystemService(android.content.Context.POWER_SERVICE) as? android.os.PowerManager
                    pm?.currentThermalStatus ?: 0
                }.getOrDefault(0)
            } else {
                0
            }
            val plannedTurboWorkers = computeThermalCappedWorkers(memGuardedWorkers, currentThermalStatus)
            var activeTurboWorkers = 1

            fun currentAnalyzingStage(): String {
                val avgMs = if (poseInferredFrames > 0) sumPoseMs / poseInferredFrames.toFloat() else 0f
                if (!useHeavyVar) {
                    return if (poseInferredFrames > 0) {
                        "Quick Scan (${String.format(Locale.US, "%.1f", avgMs)} ms/f)"
                    } else {
                        "Analyzing Video..."
                    }
                }
                return StudioTurboPolicy.formatAnalyzingStage(
                    isCpuFallback = true,
                    workerCount = activeTurboWorkers,
                    avgPoseMs = avgMs
                )
            }

            var lastUiEmitWallMs = 0L
            var lastPreviewBitmapWallMs = 0L

            // Dedicated 2-slot UI preview pool (hoisted above try for deterministic finally cleanup)
            var previewBmpSlot = 0
            var previewArgbBuffer: IntArray? = null
            var lastKnownMove = KineticMove.REGULAR

            fun processCompletedFrame(
                poseFrame: PoseFrame,
                nv21: ByteArray,
                dsW: Int,
                dsH: Int,
                currentMs: Long,
                prevProcMs: Long,
                previewBmp: Bitmap?,
                wantUiEmit: Boolean,
                isHeartbeat: Boolean = false,
                resetOpticalPrev: Boolean = false,
                precomputedRopeSignal: OpticalRopeSignal? = null,
                halpe26KeypointsXyc: FloatArray? = null,
                halpe26PresentMask: Int = 0
            ) {
                if (previewBmp != null) {
                    lastDisplayedBitmap = previewBmp
                }

                // Idle-skipped frames bypass downstream detectors to preserve EMA/PLL/VAR integrity
                if (poseFrame.isIdleSkipped || isHeartbeat) {
                    if (wantUiEmit) {
                        val frac = 0.10f + 0.85f * (currentMs.toFloat() / durationMs.toFloat()).coerceIn(0f, 1f)
                        onProgress(
                            VideoAnalysisProgress(
                                stage = currentAnalyzingStage(),
                                fraction = frac,
                                currentJumps = metricsTracker.jumpCount,
                                currentTimeMs = currentMs,
                                durationMs = durationMs,
                                currentRpm = metricsTracker.getCurrentRpm(currentMs),
                                estimatedCalories = metricsTracker.estimatedCalories,
                                currentStreak = metricsTracker.getActiveStreak(currentMs),
                                isAirborne = false,
                                style = fusionEngine.latestStyle,
                                currentMove = lastKnownMove,
                                detectedBpm = beatSyncEngine.snapshot().detectedBpm,
                                beatSyncScore = beatSyncEngine.snapshot().beatSyncScore,
                                fingerprint = fusionEngine.currentFingerprint(),
                                previewBitmap = null,
                                latestPose = null
                            )
                        )
                    }
                    return
                }

                if (resetOpticalPrev) {
                    opticalRopeTracker.resetPrevFrame()
                }

                val effW = if (isRotated90or270) dsH else dsW
                val effH = if (isRotated90or270) dsW else dsH
                if (collectedPoses.size < maxCollectedFrames) {
                    collectedPoses.add(poseFrame)
                } else {
                    telemetryCapReached = true
                }

                val aiStartNs = if (videoLogger != null) System.nanoTime() else 0L
                val det = jumpDetector.processFrame(poseFrame, isCountingActive = true)
                plyometricAnalyzer.processPoseFrame(
                    timestampMs = currentMs,
                    isAirborne = det.isAirborne,
                    poseFrame = poseFrame
                )

                val ropeSignal = if (precomputedRopeSignal != null) {
                    if (precomputedRopeSignal.ropePassConfirmed) {
                        visualPassTimestamps.add(currentMs)
                    }
                    precomputedRopeSignal
                } else if (useHeavyVar) {
                    val sig = opticalRopeTracker.processNv21Frame(
                        nv21 = nv21,
                        imgW = dsW,
                        imgH = dsH,
                        rotationDegrees = rotationDegrees,
                        effW = effW,
                        effH = effH,
                        poseFrame = poseFrame,
                        isAirborne = det.isAirborne
                    )
                    if (sig.ropePassConfirmed) {
                        visualPassTimestamps.add(currentMs)
                    }
                    sig
                } else {
                    OpticalRopeSignal()
                }

                val audioWhipNow = if (hadAudio && audioFlux100Hz.isNotEmpty()) {
                    sampleFluxMaxInWindow(audioFlux100Hz, currentMs, 15L)
                } else {
                    0f
                }
                val featV18 = if (isHalpe26Pipeline &&
                    halpe26StateBuf != null &&
                    halpe26InBuf != null &&
                    halpe26OutBuf != null &&
                    halpe26DropoutScratch != null
                ) {
                    val activeKpts = if (halpe26KeypointsXyc != null && halpe26PresentMask != 0) {
                        halpe26KeypointsXyc
                    } else {
                        halpe26DropoutScratch
                    }
                    val activeMask = if (halpe26KeypointsXyc != null && halpe26PresentMask != 0) {
                        halpe26PresentMask
                    } else {
                        0
                    }
                    extractHalpe26FeatureFrame(
                        timestampMs = currentMs,
                        imageWidth = effW,
                        imageHeight = effH,
                        keypointsXyc = activeKpts,
                        presentMask = activeMask,
                        audioHpssWhipFlux = audioWhipNow,
                        audioLocalMadZ = (audioWhipNow * 2.5f).coerceIn(0f, 6f),
                        opticalKneeAnkleEnergy = 0f,
                        stateBuf = halpe26StateBuf,
                        inBuf = halpe26InBuf,
                        outBuf = halpe26OutBuf
                    )
                } else {
                    signalExtractorV18.extract(
                        frame = poseFrame,
                        audioHpssWhipFlux = audioWhipNow,
                        audioLocalMadZ = (audioWhipNow * 2.5f).coerceIn(0f, 6f),
                        opticalKneeAnkleEnergy = 0f,
                        opticalSubFootRopeEnergy = 0f
                    )
                }
                if (collectedFeatures.size < maxCollectedFrames) {
                    collectedFeatures.add(featV18)
                    collectedAudioWhip.add(audioWhipNow)
                } else {
                    telemetryCapReached = true
                }
                trickClassifierV18.observeFrame(poseFrame, featV18)
                val temporalV18 = liveJvx8Core.step(featV18)
                val liveNeural = if (temporalV18 != null && !temporalV18.isDegradedFallback) {
                    NeuralFramePrediction(
                        jumpPeakProb = temporalV18.pJump,
                        activeSkippingProb = temporalV18.pActive,
                        combinedVarProb = (temporalV18.pJump * (baseW + activeW * temporalV18.pActive)).coerceIn(0f, 1f),
                        cleanWhipEnergy = audioWhipNow
                    )
                } else {
                    NeuralFramePrediction(cleanWhipEnergy = audioWhipNow)
                }

                var acceptedThisFrame = 0
                val cand = det.candidate
                if (cand != null) {
                    val decision = fusionEngine.evaluateCandidate(
                        candidate = cand,
                        audioHistory = audioFlux100Hz,
                        useAudioFusion = hadAudio,
                        neuralVarProb = liveNeural.combinedVarProb,
                        neuralActiveProb = liveNeural.activeSkippingProb
                    )
                    acceptedThisFrame = decision.acceptedJumps
                }

                if (hadAudio && (currentMs / 500L) != (prevProcMs.coerceAtLeast(0L) / 500L)) {
                    beatSyncEngine.updateFromAudio(audioFlux100Hz, currentMs)
                }

                val coachRes = kineticTrickCoach.processFrame(
                    frame = poseFrame,
                    isAirborne = det.isAirborne,
                    jumpAccepted = acceptedThisFrame > 0,
                    jumpAmplitude = cand?.amplitude ?: 0f,
                    audioHistory = audioFlux100Hz,
                    isShuffleMode = effectiveShuffle,
                    jumpPeakTimeMs = cand?.peakTimeMs ?: currentMs,
                    visualRopePassesInFlight = ropeSignal.passesInCurrentFlight
                )
                val kineticRes = if (!effectiveShuffle && acceptedThisFrame > 0 && temporalV18 != null) {
                    val v18Trick = trickClassifierV18.classifyJump(
                        jumpTimestampMs = cand?.peakTimeMs ?: currentMs,
                        jumpAmplitude = cand?.amplitude ?: 0f,
                        flightMs = cand?.let {
                            if (it.flightDurationMs > 0L) it.flightDurationMs.coerceIn(80L, 650L)
                            else ((it.landTimeMs - it.peakTimeMs) * 2L).coerceIn(100L, 650L)
                        } ?: 160L,
                        audioBurstsInFlight = if (audioWhipNow > 0.25f) 1 else 0,
                        visualRopePassesInFlight = ropeSignal.passesInCurrentFlight,
                        temporal = temporalV18,
                        hasWorld3D = poseFrame.capabilities.hasWorld3D
                    )
                    coachRes.copy(currentMove = v18Trick.top1)
                } else {
                    coachRes
                }
                lastKnownMove = kineticRes.currentMove

                val lastEvMs = jumpTimestamps.lastOrNull() ?: -10_000L
                val totalMovesThisFrame = when {
                    acceptedThisFrame > 0 -> acceptedThisFrame
                    effectiveShuffle && kineticRes.shuffleStepDetected && (currentMs - lastEvMs) >= 270L -> 1
                    else -> 0
                }

                if (totalMovesThisFrame > 0) {
                    val prevEvMs = jumpTimestamps.lastOrNull() ?: 0L
                    val baseEventMs = if (cand != null) {
                        (cand.peakTimeMs + 65L).coerceIn(prevEvMs + 1L, currentMs.coerceAtLeast(prevEvMs + 1L))
                    } else {
                        max(currentMs, prevEvMs + 1L)
                    }
                    val spanAvailable = (baseEventMs - prevEvMs).coerceAtLeast(totalMovesThisFrame.toLong())
                    val stepSpacing = (spanAvailable / totalMovesThisFrame).coerceIn(1L, 450L)

                    repeat(totalMovesThisFrame) { idx ->
                        val isLatestEvent = idx == totalMovesThisFrame - 1
                        val rawEvMs = baseEventMs - (totalMovesThisFrame - 1 - idx) * stepSpacing
                        val monotonicEvMs = max(rawEvMs, (jumpTimestamps.lastOrNull() ?: -1L) + 1L)
                        metricsTracker.recordJump(monotonicEvMs)
                        jumpTimestamps.add(monotonicEvMs)
                        telemetryEvents.add(
                            VideoTelemetryEvent(
                                timestampMs = monotonicEvMs,
                                jumpNumber = metricsTracker.jumpCount,
                                currentRpm = metricsTracker.getCurrentRpm(monotonicEvMs),
                                currentStreak = metricsTracker.getActiveStreak(monotonicEvMs),
                                move = if (isLatestEvent) kineticRes.currentMove else KineticMove.REGULAR,
                                calories = metricsTracker.estimatedCalories,
                                flightMs = if (isLatestEvent) (cand?.flightDurationMs ?: 0L) else 0L
                            )
                        )
                    }
                    if (hadAudio) {
                        beatSyncEngine.recordMoveOnBeat(cand?.peakTimeMs ?: currentMs)
                    }
                }

                val beatSnap = beatSyncEngine.snapshot()

                val activeLogger = videoLogger
                if (activeLogger != null) {
                    val aiUs = ((System.nanoTime() - aiStartNs) / 1000L).toInt().coerceAtLeast(1)
                    val dtFps = if (prevProcMs >= 0L && currentMs > prevProcMs) {
                        (1000.0 / (currentMs - prevProcMs)).roundToInt()
                    } else {
                        30
                    }
                    val rt = Runtime.getRuntime()
                    val heapMb = ((rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)).toInt()
                    activeLogger.recordFrame(
                        tsMs = currentMs,
                        fps = dtFps,
                        aiUs = aiUs,
                        heapMb = heapMb,
                        jumps = metricsTracker.jumpCount,
                        isAirborne = det.isAirborne,
                        moveName = kineticRes.currentMove.name,
                        formScore = kineticRes.formSnapshot.overallScore,
                        bpm = beatSnap.detectedBpm,
                        syncPct = beatSnap.beatSyncScore,
                        shRatio = kineticTrickCoach.lastShRatio,
                        ankSep = kineticTrickCoach.lastAnkSep,
                        ankDy = kineticTrickCoach.lastAnkDy,
                        knAsym = kineticTrickCoach.lastKnAsym,
                        vLxTimesVRx = kineticTrickCoach.lastVLxTimesVRx,
                        hipVx = kineticTrickCoach.lastHipVx,
                        hipStd = kineticTrickCoach.lastHipStd,
                        lPitch = kineticTrickCoach.lastLPitch,
                        rPitch = kineticTrickCoach.lastRPitch,
                        vYawL = kineticTrickCoach.lastVYawL,
                        vYawR = kineticTrickCoach.lastVYawR,
                        neuralProb = liveNeural.combinedVarProb,
                        ropeVisEnergy = if (ropeSignal.ropePassConfirmed) 1f else 0f,
                        cleanWhipEnergy = liveNeural.cleanWhipEnergy,
                        poseMs = poseFrame.inferenceMs
                    )
                }

                if (wantUiEmit) {
                    val frac = 0.10f + 0.85f * (currentMs.toFloat() / durationMs.toFloat()).coerceIn(0f, 1f)
                    onProgress(
                        VideoAnalysisProgress(
                            stage = currentAnalyzingStage(),
                            fraction = frac,
                            currentJumps = metricsTracker.jumpCount,
                            currentTimeMs = currentMs,
                            durationMs = durationMs,
                            currentRpm = metricsTracker.getCurrentRpm(currentMs),
                            estimatedCalories = metricsTracker.estimatedCalories,
                            currentStreak = metricsTracker.getActiveStreak(currentMs),
                            isAirborne = det.isAirborne,
                            style = fusionEngine.latestStyle,
                            currentMove = kineticRes.currentMove,
                            detectedBpm = beatSnap.detectedBpm,
                            beatSyncScore = beatSnap.beatSyncScore,
                            fingerprint = fusionEngine.currentFingerprint(),
                            previewBitmap = null,
                            latestPose = null
                        )
                    )
                }
            }

            val decodeCtx = StudioDecodeContext(
                uri = uri,
                mime = mime,
                durationMs = durationMs,
                rotationDegrees = rotationDegrees,
                useHeavyVar = useHeavyVar,
                effectiveShuffle = effectiveShuffle,
                proPrecisionEnabled = proPrecisionEnabled,
                flipTtaEnabled = flipTtaEnabled,
                isHalpe26Pipeline = isHalpe26Pipeline,
                ortIntraThreads = ortIntraThreads,
                minFrameStepMs = minFrameStepMs,
                effectiveInputFps = effectiveInputFps,
                isRotated90or270 = isRotated90or270,
                plannedTurboWorkers = plannedTurboWorkers,
                extractor = extractor,
                codec = primaryCodec,
                activePoseProvider = activePoseProvider,
                fusionEngine = fusionEngine,
                beatSyncEngine = beatSyncEngine,
                metricsTracker = metricsTracker,
                miniVarCollector = miniVarCollector,
                previewBitmaps = previewBitmaps,
                onProgress = onProgress,
                getAudioFlux200Hz = { audioFlux200Hz },
                getHadAudio = { hadAudio },
                getLastDisplayedBitmap = { lastDisplayedBitmap },
                setLastDisplayedBitmap = { lastDisplayedBitmap = it },
                getLastKnownMove = { lastKnownMove },
                getActiveTurboWorkers = { activeTurboWorkers },
                setActiveTurboWorkers = { activeTurboWorkers = it },
                getPoseInferredFrames = { poseInferredFrames },
                setPoseInferredFrames = { poseInferredFrames = it },
                getSumPoseMs = { sumPoseMs },
                setSumPoseMs = { sumPoseMs = it },
                getWorker0StillRunning = { worker0StillRunning },
                setWorker0StillRunning = { worker0StillRunning = it },
                onCurrentAnalyzingStage = { currentAnalyzingStage() },
                onEnsureAudioReady = { ensureAudioReady() },
                onProcessCompletedFrame = { poseFrame, nv21, dsW, dsH, currentMs, prevProcMs, previewBmp, wantUiEmit, isHeartbeat, resetOpticalPrev, precomputedRopeSignal, halpe26KeypointsXyc, halpe26PresentMask ->
                    processCompletedFrame(
                        poseFrame = poseFrame,
                        nv21 = nv21,
                        dsW = dsW,
                        dsH = dsH,
                        currentMs = currentMs,
                        prevProcMs = prevProcMs,
                        previewBmp = previewBmp,
                        wantUiEmit = wantUiEmit,
                        isHeartbeat = isHeartbeat,
                        resetOpticalPrev = resetOpticalPrev,
                        precomputedRopeSignal = precomputedRopeSignal,
                        halpe26KeypointsXyc = halpe26KeypointsXyc,
                        halpe26PresentMask = halpe26PresentMask
                    )
                },
                totalDecodedFrames = totalDecodedFrames,
                pass0SkippedFrames = pass0SkippedFrames,
                poseStrided = poseStrided,
                lastFrameMs = lastFrameMs,
                lastUiEmitWallMs = lastUiEmitWallMs,
                lastPreviewBitmapWallMs = lastPreviewBitmapWallMs,
                previewBmpSlot = previewBmpSlot,
                previewArgbBuffer = previewArgbBuffer
            )

            ensureAudioReady()
            val ranParallelTurbo = if (plannedTurboWorkers >= 2) {
                runHeavyVarTurbo(decodeCtx)
            } else {
                false
            }
            if (!ranParallelTurbo) {
                if (useHeavyVar) {
                    runHeavyVarSingleWorker(decodeCtx)
                } else {
                    runFastHybridPass(decodeCtx)
                }
            }

            totalDecodedFrames = decodeCtx.totalDecodedFrames
            pass0SkippedFrames = decodeCtx.pass0SkippedFrames
            poseStrided = decodeCtx.poseStrided
            lastFrameMs = decodeCtx.lastFrameMs
            lastUiEmitWallMs = decodeCtx.lastUiEmitWallMs
            lastPreviewBitmapWallMs = decodeCtx.lastPreviewBitmapWallMs
            previewBmpSlot = decodeCtx.previewBmpSlot
            previewArgbBuffer = decodeCtx.previewArgbBuffer

            // Early native cleanup: release PoseProvider GPU/native buffers BEFORE offline Neural VAR pass!
            resolvedCaps = activePoseProvider.capabilities
            runCatching {
                NativeRuntimeGuard.withNativeLock("STUDIO_POSE_CLOSE") {
                    activePoseProvider.close()
                }
            }
            poseProvider = null
            }

            val result = finalizeStudioAnalysis(
                ctx = StudioFinalizeContext(
                    uri = uri,
                    fileName = fileName,
                    studioMode = studioMode,
                    precisionTier = precisionTier,
                    proPrecisionEnabled = proPrecisionEnabled,
                    flipTtaEnabled = flipTtaEnabled,
                    isHalpe26Pipeline = isHalpe26Pipeline,
                    effectiveShuffle = effectiveShuffle,
                    useHeavyVar = useHeavyVar,
                    miniVarPcmBuf = miniVarPcmBuf,
                    miniVarPcmLen = miniVarPcmLen,
                    audioFlux200Hz = audioFlux200Hz,
                    audioFlux100Hz = audioFlux100Hz,
                    hadAudio = hadAudio,
                    miniVarAudioFed = miniVarAudioFed,
                    wallStartNs = wallStartNs,
                    usedSidecarFastPath = usedSidecarFastPath,
                    resolvedCaps = resolvedCaps,
                    ortIntraThreads = ortIntraThreads,
                    fusionEngine = fusionEngine,
                    kineticTrickCoach = kineticTrickCoach,
                    plyometricAnalyzer = plyometricAnalyzer,
                    beatSyncEngine = beatSyncEngine,
                    metricsTracker = metricsTracker,
                    videoLogger = videoLogger,
                    jumpTimestamps = jumpTimestamps,
                    visualPassTimestamps = visualPassTimestamps,
                    telemetryEvents = telemetryEvents,
                    collectedPoses = collectedPoses,
                    collectedFeatures = collectedFeatures,
                    collectedAudioWhip = collectedAudioWhip,
                    lastDisplayedBitmap = lastDisplayedBitmap,
                    telemetryCapReached = telemetryCapReached,
                    totalDecodedFrames = totalDecodedFrames,
                    pass0SkippedFrames = pass0SkippedFrames,
                    poseInferredFrames = poseInferredFrames,
                    sumPoseMs = sumPoseMs,
                    sourceFps = sourceFps,
                    poseStrided = poseStrided,
                    durationMs = durationMs,
                    rotationDegrees = rotationDegrees,
                    lastFrameMs = lastFrameMs,
                    sidecarDir = sidecarDir,
                    sidecarFile = sidecarFile,
                    poseCacheFile = poseCacheFile,
                    miniVarCacheFile = miniVarCacheFile,
                    miniVarCollector = miniVarCollector,
                    miniVarSummary = miniVarSummary,
                    videoFingerprint = videoFingerprint,
                    pipelineFingerprint = studioPipelineFingerprint,
                    hasMiniVarModels = hasMiniVarModels,
                    sidecarHit = sidecarHit
                ),
                checkActive = { ensureActive() }
            )
            miniVarPcmBuf = null
            analysisSucceeded = true
            result
        } finally {
            for (i in previewBitmaps.indices) {
                val bmp = previewBitmaps[i]
                if (bmp != null && (!analysisSucceeded || bmp !== lastDisplayedBitmap)) {
                    runCatching { if (!bmp.isRecycled) bmp.recycle() }
                }
                previewBitmaps[i] = null
            }
            if (!analysisSucceeded) {
                lastDisplayedBitmap?.let { bmp ->
                    runCatching { if (!bmp.isRecycled) bmp.recycle() }
                }
                lastDisplayedBitmap = null
            }
            if (!worker0StillRunning) {
                runCatching { codec?.stop() }
                runCatching { codec?.release() }
                runCatching { extractor.release() }
                poseProvider?.let { activeProvider ->
                    runCatching {
                        NativeRuntimeGuard.withNativeLock("STUDIO_POSE_CLOSE") {
                            activeProvider.close()
                        }
                    }
                }
            }
        }
    }


    private class StudioDecodeContext(
        val uri: Uri,
        val mime: String,
        val durationMs: Long,
        val rotationDegrees: Int,
        val useHeavyVar: Boolean,
        val effectiveShuffle: Boolean,
        val proPrecisionEnabled: Boolean,
        val flipTtaEnabled: Boolean,
        val isHalpe26Pipeline: Boolean,
        val ortIntraThreads: Int,
        val minFrameStepMs: Long,
        val effectiveInputFps: Float,
        val isRotated90or270: Boolean,
        val plannedTurboWorkers: Int,
        val extractor: MediaExtractor,
        val codec: MediaCodec,
        val activePoseProvider: PoseProvider,
        val fusionEngine: FusionEngine,
        val beatSyncEngine: BeatSyncEngine,
        val metricsTracker: MetricsTracker,
        val miniVarCollector: MiniVarEvidenceCollector,
        val previewBitmaps: Array<Bitmap?>,
        val onProgress: (VideoAnalysisProgress) -> Unit,
        private val getAudioFlux200Hz: () -> List<FluxSample>,
        private val getHadAudio: () -> Boolean,
        private val getLastDisplayedBitmap: () -> Bitmap?,
        private val setLastDisplayedBitmap: (Bitmap?) -> Unit,
        private val getLastKnownMove: () -> KineticMove,
        private val getActiveTurboWorkers: () -> Int,
        private val setActiveTurboWorkers: (Int) -> Unit,
        private val getPoseInferredFrames: () -> Int,
        private val setPoseInferredFrames: (Int) -> Unit,
        private val getSumPoseMs: () -> Float,
        private val setSumPoseMs: (Float) -> Unit,
        private val getWorker0StillRunning: () -> Boolean,
        private val setWorker0StillRunning: (Boolean) -> Unit,
        private val onCurrentAnalyzingStage: () -> String,
        private val onEnsureAudioReady: suspend () -> Unit,
        private val onProcessCompletedFrame: (
            PoseFrame,
            ByteArray,
            Int,
            Int,
            Long,
            Long,
            Bitmap?,
            Boolean,
            Boolean,
            Boolean,
            OpticalRopeSignal?,
            FloatArray?,
            Int
        ) -> Unit,
        var totalDecodedFrames: Int,
        var pass0SkippedFrames: Int,
        var poseStrided: Boolean,
        var lastFrameMs: Long,
        var lastUiEmitWallMs: Long,
        var lastPreviewBitmapWallMs: Long,
        var previewBmpSlot: Int,
        var previewArgbBuffer: IntArray?
    ) {
        val audioFlux200Hz: List<FluxSample> get() = getAudioFlux200Hz()
        val hadAudio: Boolean get() = getHadAudio()
        var lastDisplayedBitmap: Bitmap?
            get() = getLastDisplayedBitmap()
            set(value) = setLastDisplayedBitmap(value)
        val lastKnownMove: KineticMove get() = getLastKnownMove()
        var activeTurboWorkers: Int
            get() = getActiveTurboWorkers()
            set(value) = setActiveTurboWorkers(value)
        var poseInferredFrames: Int
            get() = getPoseInferredFrames()
            set(value) = setPoseInferredFrames(value)
        var sumPoseMs: Float
            get() = getSumPoseMs()
            set(value) = setSumPoseMs(value)
        var worker0StillRunning: Boolean
            get() = getWorker0StillRunning()
            set(value) = setWorker0StillRunning(value)

        fun currentAnalyzingStage(): String = onCurrentAnalyzingStage()

        suspend fun ensureAudioReady() = onEnsureAudioReady()

        fun processCompletedFrame(
            poseFrame: PoseFrame,
            nv21: ByteArray,
            dsW: Int,
            dsH: Int,
            currentMs: Long,
            prevProcMs: Long,
            previewBmp: Bitmap?,
            wantUiEmit: Boolean,
            isHeartbeat: Boolean = false,
            resetOpticalPrev: Boolean = false,
            precomputedRopeSignal: OpticalRopeSignal? = null,
            halpe26KeypointsXyc: FloatArray? = null,
            halpe26PresentMask: Int = 0
        ) = onProcessCompletedFrame(
            poseFrame,
            nv21,
            dsW,
            dsH,
            currentMs,
            prevProcMs,
            previewBmp,
            wantUiEmit,
            isHeartbeat,
            resetOpticalPrev,
            precomputedRopeSignal,
            halpe26KeypointsXyc,
            halpe26PresentMask
        )
    }

    private class StudioFinalizeContext(
        val uri: Uri,
        val fileName: String,
        val studioMode: VideoStudioMode,
        val precisionTier: StudioPrecisionTier,
        val proPrecisionEnabled: Boolean,
        val flipTtaEnabled: Boolean,
        val isHalpe26Pipeline: Boolean,
        val effectiveShuffle: Boolean,
        val useHeavyVar: Boolean,
        var miniVarPcmBuf: FloatArray?,
        val miniVarPcmLen: Int,
        val audioFlux200Hz: List<FluxSample>,
        val audioFlux100Hz: List<FluxSample>,
        val hadAudio: Boolean,
        var miniVarAudioFed: Boolean,
        val wallStartNs: Long,
        val usedSidecarFastPath: Boolean,
        val resolvedCaps: PoseCapabilities,
        val ortIntraThreads: Int,
        val fusionEngine: FusionEngine,
        val kineticTrickCoach: KineticTrickCoach,
        val plyometricAnalyzer: PlyometricAnalyzer,
        val beatSyncEngine: BeatSyncEngine,
        val metricsTracker: MetricsTracker,
        val videoLogger: SessionDiagnosticLogger?,
        val jumpTimestamps: ArrayList<Long>,
        val visualPassTimestamps: ArrayList<Long>,
        val telemetryEvents: ArrayList<VideoTelemetryEvent>,
        val collectedPoses: ArrayList<PoseFrame>,
        val collectedFeatures: ArrayList<FeatureFrame>,
        val collectedAudioWhip: ArrayList<Float>,
        val lastDisplayedBitmap: Bitmap?,
        val telemetryCapReached: Boolean,
        val totalDecodedFrames: Int,
        val pass0SkippedFrames: Int,
        val poseInferredFrames: Int,
        val sumPoseMs: Float,
        val sourceFps: Float,
        val poseStrided: Boolean,
        val durationMs: Long,
        val rotationDegrees: Int,
        val lastFrameMs: Long,
        val sidecarDir: File,
        val sidecarFile: File,
        val poseCacheFile: File,
        val miniVarCacheFile: File,
        val miniVarCollector: MiniVarEvidenceCollector,
        var miniVarSummary: MiniVarSummary,
        val videoFingerprint: VideoContentFingerprint,
        val pipelineFingerprint: Long,
        val hasMiniVarModels: Boolean,
        val sidecarHit: Boolean
    )

    private suspend fun runHeavyVarTurbo(ctx: StudioDecodeContext): Boolean = coroutineScope {
        with(ctx) {
            var ranParallelTurbo = false
                    val chunks = StudioTurboPolicy.buildTimeChunks(durationMs, plannedTurboWorkers)
                    val extraProviders = ArrayList<PoseProvider>(plannedTurboWorkers - 1)
                    val extraExtractors = ArrayList<MediaExtractor>(plannedTurboWorkers - 1)
                    val extraCodecs = ArrayList<MediaCodec>(plannedTurboWorkers - 1)
                    var extraInitOk = true
                    try {
                        for (w in 1 until plannedTurboWorkers) {
                            val ext = MediaExtractor()
                            val fmt: MediaFormat
                            try {
                                ext.setDataSource(context, uri, null)
                                var trackIdx = -1
                                var foundFmt: MediaFormat? = null
                                for (t in 0 until ext.trackCount) {
                                    val f = ext.getTrackFormat(t)
                                    val m = f.getString(MediaFormat.KEY_MIME) ?: continue
                                    if (m.startsWith("video/")) {
                                        trackIdx = t
                                        foundFmt = f
                                        break
                                    }
                                }
                                if (trackIdx < 0 || foundFmt == null) {
                                    throw IllegalStateException("Video track missing in parallel worker $w")
                                }
                                ext.selectTrack(trackIdx)
                                foundFmt.setInteger(
                                    MediaFormat.KEY_COLOR_FORMAT,
                                    MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
                                )
                                val warmupStartMs = (chunks[w].first - TURBO_WORKER_WARMUP_MS).coerceAtLeast(0L)
                                ext.seekTo(warmupStartMs * 1000L, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
                                fmt = foundFmt
                                extraExtractors.add(ext)
                            } catch (t: Throwable) {
                                runCatching { ext.release() }
                                throw t
                            }
                            val localMime = fmt.getString(MediaFormat.KEY_MIME) ?: mime
                            val dec = MediaCodec.createDecoderByType(localMime)
                            extraCodecs.add(dec)
                            dec.configure(fmt, null, null, 0)
                            dec.start()
                            extraProviders.add(
                                run {
                                    val workerRtm = RtmPoseOnnxProvider(
                                        context = context,
                                        flipTtaEnabled = flipTtaEnabled,
                                        intraOpThreads = ortIntraThreads.coerceIn(1, 2)
                                    )
                                    if (!workerRtm.isAvailable()) {
                                        runCatching { workerRtm.close() }
                                        throw IllegalStateException("RTMPose worker $w init failed")
                                    }
                                    workerRtm
                                }
                            )
                        }
                    } catch (_: Throwable) {
                        extraInitOk = false
                    }

                    if (!extraInitOk) {
                        for (ep in extraProviders) runCatching { ep.close() }
                        for (ec in extraCodecs) {
                            runCatching { ec.stop() }
                            runCatching { ec.release() }
                        }
                        for (ee in extraExtractors) runCatching { ee.release() }
                        extraProviders.clear()
                        extraCodecs.clear()
                        extraExtractors.clear()
                    } else {
                        activeTurboWorkers = plannedTurboWorkers
                        val estimatedTotalFrames = ((durationMs.toFloat() / minFrameStepMs.coerceAtLeast(1L).toFloat())
                            .coerceAtLeast(1f)).roundToInt()
                        val doneFramesAtomic = AtomicInteger(0)
                        val inferredAtomic = AtomicInteger(0)
                        val sumPoseUsAtomic = AtomicLong(0L)
                        val lastEmitWallAtomic = AtomicLong(0L)
                        val turboJumpsAtomic = AtomicInteger(0)
                        val cancelledAtomic = AtomicBoolean(false)
                        val workerDeferredClose = Array(plannedTurboWorkers) { AtomicBoolean(false) }
                        val workerFinished = Array(plannedTurboWorkers) { AtomicBoolean(false) }
                        val workerReclaimed = Array(plannedTurboWorkers) { AtomicBoolean(false) }
                        val workerPool = Executors.newFixedThreadPool(plannedTurboWorkers) { runnable ->
                            Thread(runnable, "Jumpvex-Turbo-CPU").apply { isDaemon = true }
                        }
                        val emptyNv21 = ByteArray(0)
                        var chunkResults: List<ChunkWorkResult>? = null

                        try {
                            NativeRuntimeGuard.withNativeLock("STUDIO_POSE_TURBO") {
                                val futures = ArrayList<Future<ChunkWorkResult>>(plannedTurboWorkers)
                                for (workerIdx in 0 until plannedTurboWorkers) {
                                    val chunkRange = chunks[workerIdx]
                                    val workerProvider: PoseProvider = if (workerIdx == 0) {
                                        activePoseProvider
                                    } else {
                                        extraProviders[workerIdx - 1]
                                    }
                                    futures.add(workerPool.submit(Callable<ChunkWorkResult> {
                                        val localExtractor = if (workerIdx == 0) extractor else extraExtractors[workerIdx - 1]
                                        val localCodec: MediaCodec? = if (workerIdx == 0) codec else extraCodecs[workerIdx - 1]
                                        val warmupStartMs = if (workerIdx > 0) {
                                            (chunkRange.first - TURBO_WORKER_WARMUP_MS).coerceAtLeast(0L)
                                        } else {
                                            chunkRange.first
                                        }
                                        val localIdleGate = IdleFrameGate(
                                            hadAudio = hadAudio,
                                            // [SSOT-01] Disable IdleFrameGate in Offline Video Studio for 100% Cloud frame/One-Euro parity
                                            enabled = false,
                                            initialLockMs = if (workerIdx == 0) IdleFrameGate.DEFAULT_INITIAL_LOCK_MS else 0L,
                                            postRollCooldownMs = STUDIO_IDLE_POST_ROLL_COOLDOWN_MS,
                                            visualWakeThresholdOverride = if (hadAudio) STUDIO_IDLE_VISUAL_WAKE_AUDIO else STUDIO_IDLE_VISUAL_WAKE_MUTED
                                        )
                                        val localJumpDetector = JumpDetector()
                                        val localRopeTracker = OpticalRopeTracker()
                                        val records = ArrayList<ChunkFrameRecord>((estimatedTotalFrames / plannedTurboWorkers) + 32)
                                        var localDecoded = 0
                                        var localInferred = 0
                                        var localSumPoseMs = 0f
                                        var localLastMs = chunkRange.first
                                        var localPreviewBmp: Bitmap? = null
                                        var previewOwnershipTransferred = false
                                        var nv21Buf = ByteArray(0)
                                        var argbScratch: IntArray? = null
                                        var poseBmp: Bitmap? = null
                                        var ref2Nv21Buf = ByteArray(0)
                                        var ref2ArgbScratch: IntArray? = null
                                        var ref2Bmp: Bitmap? = null
                                        var safeToRecyclePoseBmp = true
                                        var yRowScratch: ByteArray? = null
                                        var uRowScratch: ByteArray? = null
                                        var vRowScratch: ByteArray? = null
                                        var wasIdle = false

                                        try {
                                            val activeCodec = localCodec
                                                ?: throw IllegalStateException("Decoder unavailable for worker $workerIdx")
                                            val bufInfo = MediaCodec.BufferInfo()
                                            var inDone = false
                                            var outDone = false
                                            var consecutiveTryAgain = 0
                                            var lastProcMs = warmupStartMs - minFrameStepMs - 1L

                                            while (!outDone && !cancelledAtomic.get() && !Thread.currentThread().isInterrupted) {
                                                if (!inDone) {
                                                    val inIdx = activeCodec.dequeueInputBuffer(5_000L)
                                                    if (inIdx >= 0) {
                                                        consecutiveTryAgain = 0
                                                        val inBuf = activeCodec.getInputBuffer(inIdx)
                                                        val sampleSize = if (inBuf != null) localExtractor.readSampleData(inBuf, 0) else -1
                                                        if (sampleSize < 0) {
                                                            activeCodec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                                            inDone = true
                                                        } else {
                                                            val sampleTimeUs = localExtractor.sampleTime
                                                            activeCodec.queueInputBuffer(inIdx, 0, sampleSize, sampleTimeUs, 0)
                                                            localExtractor.advance()
                                                        }
                                                    }
                                                }
                                                val outIdx = activeCodec.dequeueOutputBuffer(bufInfo, 5_000L)
                                                if (outIdx >= 0) {
                                                    consecutiveTryAgain = 0
                                                    val isEos = (bufInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                                                    val currentMs = (bufInfo.presentationTimeUs / 1000L).coerceAtLeast(0L)
                                                    if (isEos) {
                                                        activeCodec.releaseOutputBuffer(outIdx, false)
                                                        outDone = true
                                                        continue
                                                    }
                                                    if (currentMs > chunkRange.last) {
                                                        activeCodec.releaseOutputBuffer(outIdx, false)
                                                        outDone = true
                                                        continue
                                                    }
                                                    val shouldProcess = bufInfo.size > 0 &&
                                                        currentMs >= warmupStartMs &&
                                                        (currentMs - lastProcMs >= minFrameStepMs)
                                                    if (!shouldProcess) {
                                                        activeCodec.releaseOutputBuffer(outIdx, false)
                                                        continue
                                                    }

                                                    val isWarmupFrame = workerIdx > 0 && currentMs < chunkRange.first
                                                    val prevProcMs = lastProcMs
                                                    lastProcMs = currentMs
                                                    if (!isWarmupFrame) {
                                                        localLastMs = currentMs
                                                        localDecoded++
                                                    }

                                                    val outputImage = runCatching { activeCodec.getOutputImage(outIdx) }.getOrNull()
                                                    if (outputImage == null) {
                                                        activeCodec.releaseOutputBuffer(outIdx, false)
                                                        continue
                                                    }
                                                    val dsW: Int
                                                    val dsH: Int
                                                    var ref2W = 0
                                                    var ref2H = 0
                                                    var decision = GateDecision.ACTIVE
                                                    try {
                                                        val imgW = outputImage.width
                                                        val imgH = outputImage.height
                                                        val dsStep = computeHeavyDownsampleStep(imgW, imgH)
                                                        dsW = ((imgW / dsStep) and 1.inv()).coerceAtLeast(2)
                                                        dsH = ((imgH / dsStep) and 1.inv()).coerceAtLeast(2)
                                                        val neededSize = dsW * dsH * 3 / 2
                                                        if (nv21Buf.size != neededSize) {
                                                            nv21Buf = ByteArray(neededSize)
                                                        }
                                                        val yBuf = if (dsStep > 1) {
                                                            yRowScratch?.takeIf { it.size >= imgW }
                                                                ?: ByteArray(imgW).also { yRowScratch = it }
                                                        } else null
                                                        val uvRowNeed = if (dsStep > 1) outputImage.planes[1].rowStride.coerceAtLeast(imgW) else 0
                                                        val uBuf = if (dsStep > 1) {
                                                            uRowScratch?.takeIf { it.size >= uvRowNeed }
                                                                ?: ByteArray(uvRowNeed).also { uRowScratch = it }
                                                        } else null
                                                        val vBuf = if (dsStep > 1) {
                                                            vRowScratch?.takeIf { it.size >= uvRowNeed }
                                                                ?: ByteArray(uvRowNeed).also { vRowScratch = it }
                                                        } else null
                                                        if (dsStep == 1) {
                                                            yuv420ToNv21(outputImage, nv21Buf, dsW, dsH)
                                                        } else {
                                                            yuv420ToNv21Downsampled(
                                                                image = outputImage,
                                                                out = nv21Buf,
                                                                step = dsStep,
                                                                outW = dsW,
                                                                outH = dsH,
                                                                yRowBuf = yBuf!!,
                                                                uRowBuf = uBuf!!,
                                                                vRowBuf = vBuf!!
                                                            )
                                                        }
                                                        // [T1-1] Evaluate localIdleGate exactly once before copying Ref2 NV21
                                                        decision = localIdleGate.evaluate(
                                                            timestampMs = currentMs,
                                                            yPlane = nv21Buf,
                                                            width = dsW,
                                                            height = dsH,
                                                            audioFlux200Hz = audioFlux200Hz
                                                        )
                                                        // High-res (>=360px short edge) Ref2 Eyes extraction only for unfilled time buckets in Heavy VAR
                                                        if (useHeavyVar &&
                                                            decision != GateDecision.SKIP_IDLE &&
                                                            !isWarmupFrame &&
                                                            !effectiveShuffle &&
                                                            miniVarCollector.wantsCropAt(currentMs)
                                                        ) {
                                                            runCatching {
                                                                val ref2Step = computeRef2EyeDownsampleStep(imgW, imgH)
                                                                if (ref2Step < dsStep) {
                                                                    val rw = ((imgW / ref2Step) and 1.inv()).coerceAtLeast(2)
                                                                    val rh = ((imgH / ref2Step) and 1.inv()).coerceAtLeast(2)
                                                                    val rSize = rw * rh * 3 / 2
                                                                    if (ref2Nv21Buf.size != rSize) {
                                                                        ref2Nv21Buf = ByteArray(rSize)
                                                                    }
                                                                    if (ref2Step == 1) {
                                                                        yuv420ToNv21(outputImage, ref2Nv21Buf, rw, rh)
                                                                    } else {
                                                                        yuv420ToNv21Downsampled(
                                                                            image = outputImage,
                                                                            out = ref2Nv21Buf,
                                                                            step = ref2Step,
                                                                            outW = rw,
                                                                            outH = rh,
                                                                            yRowBuf = yBuf!!,
                                                                            uRowBuf = uBuf!!,
                                                                            vRowBuf = vBuf!!
                                                                        )
                                                                    }
                                                                    ref2W = rw
                                                                    ref2H = rh
                                                                }
                                                            }.onFailure {
                                                                ref2W = 0
                                                                ref2H = 0
                                                            }
                                                        }
                                                    } finally {
                                                        runCatching { outputImage.close() }
                                                        runCatching { activeCodec.releaseOutputBuffer(outIdx, false) }
                                                    }

                                                    val effW = if (isRotated90or270) dsH else dsW
                                                    val effH = if (isRotated90or270) dsW else dsH

                                                    when (decision) {
                                                        GateDecision.SKIP_IDLE -> {
                                                            wasIdle = true
                                                            if (!isWarmupFrame) {
                                                                val idleFrame = PoseFrame(
                                                                    landmarks = emptyMap(),
                                                                    timestampMs = currentMs,
                                                                    imageWidth = effW,
                                                                    imageHeight = effH,
                                                                    isMirrored = false,
                                                                    capabilities = workerProvider.capabilities,
                                                                    isIdleSkipped = true,
                                                                    inferenceMs = 0f
                                                                )
                                                                records.add(
                                                                    ChunkFrameRecord(
                                                                        poseFrame = idleFrame,
                                                                        ropeSignal = null,
                                                                        dsW = dsW,
                                                                        dsH = dsH,
                                                                        currentMs = currentMs,
                                                                        prevProcMs = prevProcMs,
                                                                        isHeartbeat = false
                                                                    )
                                                                )
                                                            }
                                                        }
                                                        GateDecision.HEARTBEAT, GateDecision.ACTIVE -> {
                                                            val wantsRef2Crop = useHeavyVar &&
                                                                !isWarmupFrame &&
                                                                !effectiveShuffle &&
                                                                decision == GateDecision.ACTIVE &&
                                                                miniVarCollector.wantsCropAt(currentMs)
                                                            val directNv21Pose = isHalpe26Pipeline &&
                                                                workerProvider is RtmPoseOnnxProvider &&
                                                                workerProvider.isHalpe26Mode
                                                            val needLowResBmp = !directNv21Pose ||
                                                                (workerIdx == 0 && localPreviewBmp == null) ||
                                                                (wantsRef2Crop && (ref2W <= 0 || ref2H <= 0))
                                                            val bmp: Bitmap? = if (needLowResBmp) {
                                                                val neededPixels = dsW * dsH
                                                                val argbArr = argbScratch?.takeIf { it.size >= neededPixels }
                                                                    ?: IntArray(neededPixels).also { argbScratch = it }
                                                                val converted = nv21ToUnrotatedArgbBitmap(
                                                                    nv21 = nv21Buf,
                                                                    width = dsW,
                                                                    height = dsH,
                                                                    argbBuf = argbArr,
                                                                    reuseBitmap = poseBmp
                                                                )
                                                                poseBmp = converted
                                                                if (workerIdx == 0 && localPreviewBmp == null && converted != null) {
                                                                    localPreviewBmp = copyRotatedPreviewBitmap(
                                                                        srcBmp = converted,
                                                                        rotationDegrees = rotationDegrees,
                                                                        reusePreviewBmp = null
                                                                    )
                                                                }
                                                                converted
                                                            } else {
                                                                null
                                                            }
                                                            val frameInput = FrameInput(
                                                                timestampNs = currentMs * 1_000_000L,
                                                                width = effW,
                                                                height = effH,
                                                                rotationDegrees = rotationDegrees,
                                                                isMirrored = false,
                                                                bitmap = if (directNv21Pose) null else bmp,
                                                                nv21 = nv21Buf,
                                                                rawWidth = dsW,
                                                                rawHeight = dsH
                                                            )
                                                            safeToRecyclePoseBmp = false
                                                            val poseFrame = workerProvider.detect(frameInput)
                                                            var recH26Kpts: FloatArray? = null
                                                            var recH26Mask = 0
                                                            if (!isWarmupFrame &&
                                                                isHalpe26Pipeline &&
                                                                decision == GateDecision.ACTIVE &&
                                                                workerProvider is RtmPoseOnnxProvider &&
                                                                workerProvider.isHalpe26Mode
                                                            ) {
                                                                val kpts = FloatArray(JumpvexNativeBridge.POSE_ROI_KEYPOINTS_FLOATS)
                                                                val mask = workerProvider.copyLastHalpe26Keypoints(kpts)
                                                                if (mask != 0) {
                                                                    recH26Kpts = kpts
                                                                    recH26Mask = mask
                                                                }
                                                            }
                                                            if (wantsRef2Crop) {
                                                                val eyeBmp = if (ref2W > 0 && ref2H > 0) {
                                                                    val rPixels = ref2W * ref2H
                                                                    val rArgb = ref2ArgbScratch?.takeIf { it.size >= rPixels }
                                                                        ?: IntArray(rPixels).also { ref2ArgbScratch = it }
                                                                    ref2Bmp = nv21ToUnrotatedArgbBitmap(
                                                                        nv21 = ref2Nv21Buf,
                                                                        width = ref2W,
                                                                        height = ref2H,
                                                                        argbBuf = rArgb,
                                                                        reuseBitmap = ref2Bmp
                                                                    )
                                                                    ref2Bmp ?: bmp
                                                                } else {
                                                                    bmp
                                                                }
                                                                miniVarCollector.observePoseFrame(
                                                                    eyeBmp,
                                                                    poseFrame,
                                                                    rotationDegrees,
                                                                    frameTimestampMs = currentMs
                                                                )
                                                            }
                                                            safeToRecyclePoseBmp = true
                                                            if (!isWarmupFrame) {
                                                                localInferred++
                                                                localSumPoseMs += poseFrame.inferenceMs
                                                                inferredAtomic.incrementAndGet()
                                                                sumPoseUsAtomic.addAndGet((poseFrame.inferenceMs * 1000f).toLong().coerceAtLeast(0L))
                                                            }

                                                            val isHb = decision == GateDecision.HEARTBEAT
                                                            val ropeSig = if (isHb) {
                                                                wasIdle = true
                                                                null
                                                            } else {
                                                                if (wasIdle) {
                                                                    localRopeTracker.resetPrevFrame()
                                                                    wasIdle = false
                                                                }
                                                                val localDet = localJumpDetector.processFrame(poseFrame, isCountingActive = true)
                                                                if (!isWarmupFrame && localDet.jumpDetected) turboJumpsAtomic.incrementAndGet()
                                                                localRopeTracker.processNv21Frame(
                                                                    nv21 = nv21Buf,
                                                                    imgW = dsW,
                                                                    imgH = dsH,
                                                                    rotationDegrees = rotationDegrees,
                                                                    effW = effW,
                                                                    effH = effH,
                                                                    poseFrame = poseFrame,
                                                                    isAirborne = localDet.isAirborne
                                                                )
                                                            }
                                                            if (!isWarmupFrame) {
                                                                records.add(
                                                                    ChunkFrameRecord(
                                                                        poseFrame = poseFrame,
                                                                        ropeSignal = ropeSig,
                                                                        dsW = dsW,
                                                                        dsH = dsH,
                                                                        currentMs = currentMs,
                                                                        prevProcMs = prevProcMs,
                                                                        isHeartbeat = isHb,
                                                                        halpe26KeypointsXyc = recH26Kpts,
                                                                        halpe26PresentMask = recH26Mask
                                                                    )
                                                                )
                                                            }
                                                        }
                                                    }

                                                    if (isWarmupFrame) continue
                                                    val doneNow = doneFramesAtomic.incrementAndGet()
                                                    val nowWall = System.nanoTime() / 1_000_000L
                                                    val prevEmit = lastEmitWallAtomic.get()
                                                    if (nowWall - prevEmit >= 150L && lastEmitWallAtomic.compareAndSet(prevEmit, nowWall)) {
                                                        val inf = inferredAtomic.get().coerceAtLeast(1)
                                                        val avgMs = (sumPoseUsAtomic.get().toFloat() / 1000f) / inf.toFloat()
                                                        val frac = 0.10f + 0.80f * (doneNow.toFloat() / estimatedTotalFrames.toFloat()).coerceIn(0f, 1f)
                                                        onProgress(
                                                            VideoAnalysisProgress(
                                                                stage = StudioTurboPolicy.formatAnalyzingStage(
                                                                    isCpuFallback = true,
                                                                    workerCount = plannedTurboWorkers,
                                                                    avgPoseMs = avgMs
                                                                ),
                                                                fraction = frac,
                                                                currentJumps = turboJumpsAtomic.get(),
                                                                currentTimeMs = ((frac - 0.10f) / 0.80f * durationMs).toLong().coerceIn(0L, durationMs),
                                                                durationMs = durationMs
                                                            )
                                                        )
                                                    }
                                                } else if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                                                    consecutiveTryAgain = 0
                                                } else if (outIdx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                                                    consecutiveTryAgain++
                                                    if ((inDone && consecutiveTryAgain >= 400) || consecutiveTryAgain >= 1000) {
                                                        outDone = true
                                                    }
                                                }
                                            }

                                            previewOwnershipTransferred = true
                                            ChunkWorkResult(
                                                frames = records,
                                                decodedFrames = localDecoded,
                                                skippedIdle = localIdleGate.totalSkipped,
                                                inferredFrames = localInferred,
                                                sumPoseMs = localSumPoseMs,
                                                lastFrameMs = localLastMs,
                                                previewBitmap = localPreviewBmp
                                            )
                                        } finally {
                                            if (!previewOwnershipTransferred) {
                                                localPreviewBmp?.let { bmp ->
                                                    runCatching { if (!bmp.isRecycled) bmp.recycle() }
                                                }
                                                localPreviewBmp = null
                                            }
                                            if (safeToRecyclePoseBmp) {
                                                runCatching { poseBmp?.recycle() }
                                            }
                                            poseBmp = null
                                            runCatching { ref2Bmp?.recycle() }
                                            ref2Bmp = null
                                            workerFinished[workerIdx].set(true)
                                            if (workerDeferredClose[workerIdx].get() && workerReclaimed[workerIdx].compareAndSet(false, true)) {
                                                runCatching { localCodec?.stop() }
                                                runCatching { localCodec?.release() }
                                                runCatching { localExtractor.release() }
                                                runCatching {
                                                    NativeRuntimeGuard.withNativeLock("STUDIO_POSE_CLOSE") {
                                                        workerProvider.close()
                                                    }
                                                }
                                            }
                                        }
                                    }))
                                }

                                val collected = ArrayList<ChunkWorkResult>(plannedTurboWorkers)
                                try {
                                    for (f in futures) {
                                        while (true) {
                                            ensureActive()
                                            try {
                                                collected.add(f.get(150L, TimeUnit.MILLISECONDS))
                                                break
                                            } catch (_: TimeoutException) {
                                                // Continue polling while respecting coroutine cancellation
                                            }
                                        }
                                    }
                                    chunkResults = collected
                                } catch (t: Throwable) {
                                    cancelledAtomic.set(true)
                                    val recycledBitmaps = HashSet<Bitmap>()
                                    for (res in collected) {
                                        res.previewBitmap?.let { bmp ->
                                            if (recycledBitmaps.add(bmp)) {
                                                runCatching { if (!bmp.isRecycled) bmp.recycle() }
                                            }
                                        }
                                    }
                                    for (f in futures) {
                                        if (f.isDone && !f.isCancelled) {
                                            runCatching { f.get().previewBitmap }
                                                .getOrNull()
                                                ?.let { bmp ->
                                                    if (recycledBitmaps.add(bmp)) {
                                                        runCatching { if (!bmp.isRecycled) bmp.recycle() }
                                                    }
                                                }
                                        }
                                        runCatching { f.cancel(true) }
                                    }
                                    throw t
                                }
                            }
                        } catch (t: Throwable) {
                            if (t is kotlinx.coroutines.CancellationException) throw t
                            // Graceful fallback only if worker 0 had not consumed the primary codec
                            chunkResults = null
                            throw t
                        } finally {
                            cancelledAtomic.set(true)
                            runCatching { workerPool.shutdownNow() }
                            val wasInterrupted = Thread.interrupted()
                            val terminated = try {
                                workerPool.awaitTermination(5L, TimeUnit.SECONDS)
                            } catch (_: InterruptedException) {
                                false
                            } finally {
                                if (wasInterrupted) Thread.currentThread().interrupt()
                            }
                            if (terminated) {
                                for (w in 1 until plannedTurboWorkers) {
                                    if (workerReclaimed[w].compareAndSet(false, true)) {
                                        runCatching { extraProviders[w - 1].close() }
                                        runCatching { extraCodecs[w - 1].stop() }
                                        runCatching { extraCodecs[w - 1].release() }
                                        runCatching { extraExtractors[w - 1].release() }
                                    }
                                }
                            } else {
                                worker0StillRunning = true
                                for (w in 0 until plannedTurboWorkers) {
                                    workerDeferredClose[w].set(true)
                                    if (workerFinished[w].get() && workerReclaimed[w].compareAndSet(false, true)) {
                                        if (w == 0) {
                                            runCatching { codec?.stop() }
                                            runCatching { codec?.release() }
                                            runCatching { extractor.release() }
                                            runCatching {
                                                NativeRuntimeGuard.withNativeLock("STUDIO_POSE_CLOSE") {
                                                    activePoseProvider.close()
                                                }
                                            }
                                        } else {
                                            runCatching { extraCodecs[w - 1].stop() }
                                            runCatching { extraCodecs[w - 1].release() }
                                            runCatching { extraExtractors[w - 1].release() }
                                            runCatching {
                                                NativeRuntimeGuard.withNativeLock("STUDIO_POSE_CLOSE") {
                                                    extraProviders[w - 1].close()
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        val results = chunkResults
                        if (results != null) {
                            ranParallelTurbo = true
                            for (res in results) {
                                totalDecodedFrames += res.decodedFrames
                                pass0SkippedFrames += res.skippedIdle
                                poseInferredFrames += res.inferredFrames
                                sumPoseMs += res.sumPoseMs
                                if (res.lastFrameMs > lastFrameMs) lastFrameMs = res.lastFrameMs
                                if (res.previewBitmap != null && lastDisplayedBitmap == null) {
                                    lastDisplayedBitmap = res.previewBitmap
                                }
                            }
                            for (res in results) {
                                for (rec in res.frames) {
                                    processCompletedFrame(
                                        poseFrame = rec.poseFrame,
                                        nv21 = emptyNv21,
                                        dsW = rec.dsW,
                                        dsH = rec.dsH,
                                        currentMs = rec.currentMs,
                                        prevProcMs = rec.prevProcMs,
                                        previewBmp = null,
                                        wantUiEmit = false,
                                        isHeartbeat = rec.isHeartbeat,
                                        resetOpticalPrev = false,
                                        precomputedRopeSignal = rec.ropeSignal,
                                        halpe26KeypointsXyc = rec.halpe26KeypointsXyc,
                                        halpe26PresentMask = rec.halpe26PresentMask
                                    )
                                }
                            }
                            onProgress(
                                VideoAnalysisProgress(
                                    stage = currentAnalyzingStage(),
                                    fraction = 0.94f,
                                    currentJumps = metricsTracker.jumpCount,
                                    currentTimeMs = durationMs,
                                    durationMs = durationMs,
                                    currentRpm = metricsTracker.getCurrentRpm(lastFrameMs),
                                    estimatedCalories = metricsTracker.estimatedCalories,
                                    currentStreak = metricsTracker.getActiveStreak(lastFrameMs),
                                    style = fusionEngine.latestStyle,
                                    currentMove = lastKnownMove,
                                    detectedBpm = beatSyncEngine.snapshot().detectedBpm,
                                    beatSyncScore = beatSyncEngine.snapshot().beatSyncScore,
                                    fingerprint = fusionEngine.currentFingerprint()
                                )
                            )
                        }
                    }
            ranParallelTurbo
        }
    }

    private suspend fun runHeavyVarSingleWorker(ctx: StudioDecodeContext) {
        with(ctx) {
                val idleGate = IdleFrameGate(
                    hadAudio = hadAudio,
                    // [SSOT-01] Disable IdleFrameGate in Offline Video Studio for 100% Cloud frame/One-Euro parity
                    enabled = false,
                    postRollCooldownMs = STUDIO_IDLE_POST_ROLL_COOLDOWN_MS,
                    visualWakeThresholdOverride = if (hadAudio) STUDIO_IDLE_VISUAL_WAKE_AUDIO else STUDIO_IDLE_VISUAL_WAKE_MUTED
                )
                val strideInterpolator = PoseStrideInterpolator(effectiveInputFps)

                class HeavyFrameSlot {
                    var nv21: ByteArray = ByteArray(0)
                    var argbScratch: IntArray? = null
                    var poseBitmap: Bitmap? = null
                    var ref2Nv21: ByteArray = ByteArray(0)
                    var ref2W: Int = 0
                    var ref2H: Int = 0
                    var dsW: Int = 0
                    var dsH: Int = 0
                    var currentMs: Long = 0L
                    var prevProcMs: Long = -1000L
                    var gateDecision: GateDecision = GateDecision.ACTIVE
                }

                // [T1-2] 3 slots (producer + 1 queued + consumer) cuts HeavyFrameSlot RAM by 40%
                // while keeping per-slot ref2Nv21 isolated from producer/consumer race (T1-6).
                val allSlots = Array(3) { HeavyFrameSlot() }
                val freeSlots = Channel<HeavyFrameSlot>(3)
                for (s in allSlots) freeSlots.trySend(s)
                val workChannel = Channel<HeavyFrameSlot>(
                    capacity = 1,
                    onUndeliveredElement = { undelivered -> freeSlots.trySend(undelivered) }
                )

                try {
                    coroutineScope {
                        // Stage 1 Producer: MediaCodec Decode + <=320px NV21 + IdleFrameGate + Unrotated ARGB
                        launch(Dispatchers.Default) {
                            val bufferInfo = MediaCodec.BufferInfo()
                            var inputDone = false
                            var outputDone = false
                            var lastProcessedMs = -1000L
                            var yRowScratch: ByteArray? = null
                            var uRowScratch: ByteArray? = null
                            var vRowScratch: ByteArray? = null
                            var heldSlot: HeavyFrameSlot? = null
                            var consecutiveTryAgain = 0
                            try {
                                while (!outputDone) {
                                    ensureActive()
                                    if (!inputDone) {
                                        val inIdx = codec.dequeueInputBuffer(5_000L)
                                        if (inIdx >= 0) {
                                            consecutiveTryAgain = 0
                                            val inBuf = codec.getInputBuffer(inIdx)
                                            val sampleSize = if (inBuf != null) extractor.readSampleData(inBuf, 0) else -1
                                            if (sampleSize < 0) {
                                                codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                                inputDone = true
                                            } else {
                                                codec.queueInputBuffer(inIdx, 0, sampleSize, extractor.sampleTime, 0)
                                                extractor.advance()
                                            }
                                        }
                                    }

                                    val outIdx = codec.dequeueOutputBuffer(bufferInfo, 5_000L)
                                    if (outIdx >= 0) {
                                        consecutiveTryAgain = 0
                                        val isEos = (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                                        val currentMs = (bufferInfo.presentationTimeUs / 1000L).coerceAtLeast(0L)
                                        val shouldProcess = !isEos && bufferInfo.size > 0 &&
                                            (currentMs - lastProcessedMs >= minFrameStepMs)

                                        if (shouldProcess) {
                                            val prevProcMs = lastProcessedMs
                                            lastProcessedMs = currentMs
                                            lastFrameMs = currentMs
                                            totalDecodedFrames++

                                            val outputImage = runCatching { codec.getOutputImage(outIdx) }.getOrNull()
                                            if (outputImage != null) {
                                                val dsW: Int
                                                val dsH: Int
                                                val slot: HeavyFrameSlot
                                                try {
                                                    val imgW = outputImage.width
                                                    val imgH = outputImage.height
                                                    val dsStep = computeHeavyDownsampleStep(imgW, imgH)
                                                    dsW = ((imgW / dsStep) and 1.inv()).coerceAtLeast(2)
                                                    dsH = ((imgH / dsStep) and 1.inv()).coerceAtLeast(2)
                                                    val neededSize = dsW * dsH * 3 / 2

                                                    slot = freeSlots.receive()
                                                    heldSlot = slot
                                                    if (slot.nv21.size != neededSize) {
                                                        slot.nv21 = ByteArray(neededSize)
                                                    }
                                                    slot.ref2W = 0
                                                    slot.ref2H = 0
                                                    val yBuf = if (dsStep > 1) {
                                                        yRowScratch?.takeIf { it.size >= imgW }
                                                            ?: ByteArray(imgW).also { yRowScratch = it }
                                                    } else null
                                                    val uvRowNeed = if (dsStep > 1) outputImage.planes[1].rowStride.coerceAtLeast(imgW) else 0
                                                    val uBuf = if (dsStep > 1) {
                                                        uRowScratch?.takeIf { it.size >= uvRowNeed }
                                                            ?: ByteArray(uvRowNeed).also { uRowScratch = it }
                                                    } else null
                                                    val vBuf = if (dsStep > 1) {
                                                        vRowScratch?.takeIf { it.size >= uvRowNeed }
                                                            ?: ByteArray(uvRowNeed).also { vRowScratch = it }
                                                    } else null
                                                    if (dsStep == 1) {
                                                        yuv420ToNv21(outputImage, slot.nv21, dsW, dsH)
                                                    } else {
                                                        yuv420ToNv21Downsampled(
                                                            image = outputImage,
                                                            out = slot.nv21,
                                                            step = dsStep,
                                                            outW = dsW,
                                                            outH = dsH,
                                                            yRowBuf = yBuf!!,
                                                            uRowBuf = uBuf!!,
                                                            vRowBuf = vBuf!!
                                                        )
                                                    }
                                                    // [T1-1] Evaluate IdleFrameGate exactly once before copying Ref2 NV21
                                                    val decision = idleGate.evaluate(
                                                        timestampMs = currentMs,
                                                        yPlane = slot.nv21,
                                                        width = dsW,
                                                        height = dsH,
                                                        audioFlux200Hz = audioFlux200Hz
                                                    )
                                                    slot.gateDecision = decision
                                                    if (decision != GateDecision.SKIP_IDLE &&
                                                        !effectiveShuffle &&
                                                        miniVarCollector.wantsCropAt(currentMs)
                                                    ) {
                                                        runCatching {
                                                            val ref2Step = computeRef2EyeDownsampleStep(imgW, imgH)
                                                            if (ref2Step < dsStep) {
                                                                val rw = ((imgW / ref2Step) and 1.inv()).coerceAtLeast(2)
                                                                val rh = ((imgH / ref2Step) and 1.inv()).coerceAtLeast(2)
                                                                val rSize = rw * rh * 3 / 2
                                                                if (slot.ref2Nv21.size != rSize) {
                                                                    slot.ref2Nv21 = ByteArray(rSize)
                                                                }
                                                                if (ref2Step == 1) {
                                                                    yuv420ToNv21(outputImage, slot.ref2Nv21, rw, rh)
                                                                } else {
                                                                    yuv420ToNv21Downsampled(
                                                                        image = outputImage,
                                                                        out = slot.ref2Nv21,
                                                                        step = ref2Step,
                                                                        outW = rw,
                                                                        outH = rh,
                                                                        yRowBuf = yBuf!!,
                                                                        uRowBuf = uBuf!!,
                                                                        vRowBuf = vBuf!!
                                                                    )
                                                                }
                                                                slot.ref2W = rw
                                                                slot.ref2H = rh
                                                            }
                                                        }.onFailure {
                                                            slot.ref2W = 0
                                                            slot.ref2H = 0
                                                        }
                                                    }
                                                } finally {
                                                    runCatching { outputImage.close() }
                                                    runCatching { codec.releaseOutputBuffer(outIdx, false) }
                                                }
                                                val decision = slot.gateDecision
                                                slot.dsW = dsW
                                                slot.dsH = dsH
                                                slot.currentMs = currentMs
                                                slot.prevProcMs = prevProcMs

                                                val directNv21Pose = isHalpe26Pipeline &&
                                                    activePoseProvider is RtmPoseOnnxProvider &&
                                                    activePoseProvider.isHalpe26Mode
                                                val needsLowResBmp = !directNv21Pose ||
                                                    lastDisplayedBitmap == null ||
                                                    (decision == GateDecision.ACTIVE &&
                                                        !effectiveShuffle &&
                                                        miniVarCollector.wantsCropAt(currentMs) &&
                                                        (slot.ref2W <= 0 || slot.ref2H <= 0))
                                                if (decision != GateDecision.SKIP_IDLE && needsLowResBmp) {
                                                    val neededPixels = dsW * dsH
                                                    val argbArr = slot.argbScratch?.takeIf { it.size >= neededPixels }
                                                        ?: IntArray(neededPixels).also { slot.argbScratch = it }
                                                    slot.poseBitmap = nv21ToUnrotatedArgbBitmap(
                                                        nv21 = slot.nv21,
                                                        width = dsW,
                                                        height = dsH,
                                                        argbBuf = argbArr,
                                                        reuseBitmap = slot.poseBitmap
                                                    )
                                                }

                                                heldSlot = null
                                                workChannel.send(slot)
                                            } else {
                                                codec.releaseOutputBuffer(outIdx, false)
                                            }
                                        } else {
                                            codec.releaseOutputBuffer(outIdx, false)
                                        }

                                        if (isEos) outputDone = true
                                    } else if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                                        consecutiveTryAgain = 0
                                    } else if (outIdx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                                        consecutiveTryAgain++
                                        if ((inputDone && consecutiveTryAgain >= 400) || consecutiveTryAgain >= 1000) {
                                            outputDone = true
                                        }
                                    }
                                }
                            } finally {
                                heldSlot?.let { freeSlots.trySend(it) }
                                workChannel.close()
                            }
                        }

                        // Stage 2 Consumer: RtmPoseOnnxProvider (Halpe26) + PoseStrideInterpolator + Downstream AI
                        launch(Dispatchers.Default) {
                            var lastInferredPose: PoseFrame? = null
                            var pendingSkippedSlot: HeavyFrameSlot? = null
                            var wasIdleBefore = false
                            var lastWantUi = false
                            var sharedRef2ArgbScratch: IntArray? = null
                            var sharedRef2Bitmap: Bitmap? = null
                            val singleHalpe26KptScratch = if (isHalpe26Pipeline) {
                                FloatArray(JumpvexNativeBridge.POSE_ROI_KEYPOINTS_FLOATS)
                            } else {
                                null
                            }

                            fun buildUiPreviewOrNull(srcBmp: Bitmap?): Bitmap? {
                                val nowWallMs = System.nanoTime() / 1_000_000L
                                // Capture only 1 initial thumbnail for finalPreviewBitmap; skip continuous UI video frame copies during analysis
                                val previewSrc = if (lastDisplayedBitmap == null) srcBmp else null
                                val wantUi = previewSrc != null || (nowWallMs - lastUiEmitWallMs >= 120L)
                                if (wantUi) lastUiEmitWallMs = nowWallMs
                                lastWantUi = wantUi
                                return if (previewSrc != null) {
                                    lastPreviewBitmapWallMs = nowWallMs
                                    val copy = copyRotatedPreviewBitmap(
                                        srcBmp = previewSrc,
                                        rotationDegrees = rotationDegrees,
                                        reusePreviewBmp = previewBitmaps[previewBmpSlot]
                                    )
                                    if (copy != null) {
                                        previewBitmaps[previewBmpSlot] = copy
                                        previewBmpSlot = 1 - previewBmpSlot
                                    }
                                    copy
                                } else {
                                    null
                                }
                            }

                            fun flushPendingSkippedWithAnchor(anchor: PoseFrame) {
                                val skipped = pendingSkippedSlot ?: return
                                pendingSkippedSlot = null
                                try {
                                    val heldPose = anchor.copy(timestampMs = skipped.currentMs, inferenceMs = 0f)
                                    val previewBmp = buildUiPreviewOrNull(skipped.poseBitmap)
                                    processCompletedFrame(
                                        poseFrame = heldPose,
                                        nv21 = skipped.nv21,
                                        dsW = skipped.dsW,
                                        dsH = skipped.dsH,
                                        currentMs = skipped.currentMs,
                                        prevProcMs = skipped.prevProcMs,
                                        previewBmp = previewBmp,
                                        wantUiEmit = lastWantUi,
                                        resetOpticalPrev = false
                                    )
                                } finally {
                                    freeSlots.trySend(skipped)
                                }
                            }

                            try {
                                for (slot in workChannel) {
                                    val effW = if (isRotated90or270) slot.dsH else slot.dsW
                                    val effH = if (isRotated90or270) slot.dsW else slot.dsH

                                    when (slot.gateDecision) {
                                        GateDecision.SKIP_IDLE -> {
                                            try {
                                                lastInferredPose?.let { flushPendingSkippedWithAnchor(it) }
                                                wasIdleBefore = true
                                                val idleFrame = PoseFrame(
                                                    landmarks = emptyMap(),
                                                    timestampMs = slot.currentMs,
                                                    imageWidth = effW,
                                                    imageHeight = effH,
                                                    isMirrored = false,
                                                    capabilities = activePoseProvider.capabilities,
                                                    isIdleSkipped = true,
                                                    inferenceMs = 0f
                                                )
                                                buildUiPreviewOrNull(null)
                                                processCompletedFrame(
                                                    poseFrame = idleFrame,
                                                    nv21 = slot.nv21,
                                                    dsW = slot.dsW,
                                                    dsH = slot.dsH,
                                                    currentMs = slot.currentMs,
                                                    prevProcMs = slot.prevProcMs,
                                                    previewBmp = null,
                                                    wantUiEmit = lastWantUi
                                                )
                                            } finally {
                                                freeSlots.trySend(slot)
                                            }
                                        }

                                        GateDecision.HEARTBEAT -> {
                                            try {
                                                lastInferredPose?.let { flushPendingSkippedWithAnchor(it) }
                                                wasIdleBefore = true
                                                val frameInput = FrameInput(
                                                    timestampNs = slot.currentMs * 1_000_000L,
                                                    width = effW,
                                                    height = effH,
                                                    rotationDegrees = rotationDegrees,
                                                    isMirrored = false,
                                                    bitmap = slot.poseBitmap,
                                                    nv21 = slot.nv21,
                                                    rawWidth = slot.dsW,
                                                    rawHeight = slot.dsH
                                                )
                                                val hbPose = NativeRuntimeGuard.withNativeLock("STUDIO_POSE") {
                                                    activePoseProvider.detect(frameInput)
                                                }
                                                poseInferredFrames++
                                                sumPoseMs += hbPose.inferenceMs
                                                val previewBmp = buildUiPreviewOrNull(slot.poseBitmap)
                                                processCompletedFrame(
                                                    poseFrame = hbPose,
                                                    nv21 = slot.nv21,
                                                    dsW = slot.dsW,
                                                    dsH = slot.dsH,
                                                    currentMs = slot.currentMs,
                                                    prevProcMs = slot.prevProcMs,
                                                    previewBmp = previewBmp,
                                                    wantUiEmit = lastWantUi,
                                                    isHeartbeat = true
                                                )
                                            } finally {
                                                freeSlots.trySend(slot)
                                            }
                                        }

                                        GateDecision.ACTIVE -> {
                                            // Heavy VAR prioritizes 100% 30 FPS pose fidelity (zero 15 FPS interpolation peak clipping)
                                            val skipForStride = false
                                            if (skipForStride) {
                                                pendingSkippedSlot = slot
                                            } else {
                                                try {
                                                    val frameInput = FrameInput(
                                                        timestampNs = slot.currentMs * 1_000_000L,
                                                        width = effW,
                                                        height = effH,
                                                        rotationDegrees = rotationDegrees,
                                                        isMirrored = false,
                                                        bitmap = slot.poseBitmap,
                                                        nv21 = slot.nv21,
                                                        rawWidth = slot.dsW,
                                                        rawHeight = slot.dsH
                                                    )
                                                    val poseFrame = NativeRuntimeGuard.withNativeLock("STUDIO_POSE") {
                                                        activePoseProvider.detect(frameInput)
                                                    }
                                                    val activeH26Mask = if (singleHalpe26KptScratch != null &&
                                                        activePoseProvider is RtmPoseOnnxProvider &&
                                                        activePoseProvider.isHalpe26Mode
                                                    ) {
                                                        activePoseProvider.copyLastHalpe26Keypoints(singleHalpe26KptScratch)
                                                    } else {
                                                        0
                                                    }
                                                    if (!effectiveShuffle && miniVarCollector.wantsCropAt(slot.currentMs)) {
                                                        val eyeBmp = if (slot.ref2W > 0 && slot.ref2H > 0) {
                                                            val rPixels = slot.ref2W * slot.ref2H
                                                            val rArgb = sharedRef2ArgbScratch?.takeIf { it.size >= rPixels }
                                                                ?: IntArray(rPixels).also { sharedRef2ArgbScratch = it }
                                                            sharedRef2Bitmap = nv21ToUnrotatedArgbBitmap(
                                                                nv21 = slot.ref2Nv21,
                                                                width = slot.ref2W,
                                                                height = slot.ref2H,
                                                                argbBuf = rArgb,
                                                                reuseBitmap = sharedRef2Bitmap
                                                            )
                                                            sharedRef2Bitmap ?: slot.poseBitmap
                                                        } else {
                                                            slot.poseBitmap
                                                        }
                                                        miniVarCollector.observePoseFrame(
                                                            eyeBmp,
                                                            poseFrame,
                                                            rotationDegrees,
                                                            frameTimestampMs = slot.currentMs
                                                        )
                                                    }
                                                    poseInferredFrames++
                                                    sumPoseMs += poseFrame.inferenceMs
                                                    strideInterpolator.recordInferenceMs(poseFrame.inferenceMs)

                                                    // Interpolate any 1-frame lookahead strided slot in strict chronological order
                                                    val skipped = pendingSkippedSlot
                                                    val prevPose = lastInferredPose
                                                    if (skipped != null && prevPose != null) {
                                                        pendingSkippedSlot = null
                                                        try {
                                                            val midPose = PoseStrideInterpolator.interpolate(
                                                                prev = prevPose,
                                                                next = poseFrame,
                                                                targetTsMs = skipped.currentMs
                                                            )
                                                            val midPreview = buildUiPreviewOrNull(skipped.poseBitmap)
                                                            processCompletedFrame(
                                                                poseFrame = midPose,
                                                                nv21 = skipped.nv21,
                                                                dsW = skipped.dsW,
                                                                dsH = skipped.dsH,
                                                                currentMs = skipped.currentMs,
                                                                prevProcMs = skipped.prevProcMs,
                                                                previewBmp = midPreview,
                                                                wantUiEmit = lastWantUi,
                                                                resetOpticalPrev = false
                                                            )
                                                        } finally {
                                                            freeSlots.trySend(skipped)
                                                        }
                                                    }

                                                    val previewBmp = buildUiPreviewOrNull(slot.poseBitmap)
                                                    processCompletedFrame(
                                                        poseFrame = poseFrame,
                                                        nv21 = slot.nv21,
                                                        dsW = slot.dsW,
                                                        dsH = slot.dsH,
                                                        currentMs = slot.currentMs,
                                                        prevProcMs = slot.prevProcMs,
                                                        previewBmp = previewBmp,
                                                        wantUiEmit = lastWantUi,
                                                        resetOpticalPrev = wasIdleBefore,
                                                        halpe26KeypointsXyc = if (activeH26Mask != 0) singleHalpe26KptScratch else null,
                                                        halpe26PresentMask = activeH26Mask
                                                    )
                                                    lastInferredPose = poseFrame
                                                    wasIdleBefore = false
                                                } finally {
                                                    freeSlots.trySend(slot)
                                                }
                                            }
                                        }
                                    }
                                }
                                // EOS flush of any final pending lookahead slot
                                lastInferredPose?.let { flushPendingSkippedWithAnchor(it) }
                            } catch (t: Throwable) {
                                pendingSkippedSlot?.let { freeSlots.trySend(it) }
                                pendingSkippedSlot = null
                                workChannel.cancel()
                                freeSlots.cancel()
                                throw t
                            } finally {
                                runCatching { sharedRef2Bitmap?.recycle() }
                                sharedRef2Bitmap = null
                            }
                        }
                    }
                } finally {
                    workChannel.cancel()
                    freeSlots.cancel()
                    for (s in allSlots) {
                        runCatching { s.poseBitmap?.recycle() }
                        s.poseBitmap = null
                        s.ref2W = 0
                        s.ref2H = 0
                    }
                }
                pass0SkippedFrames = idleGate.totalSkipped
                poseStrided = strideInterpolator.isStrided
        }
    }

    private suspend fun runFastHybridPass(ctx: StudioDecodeContext) = coroutineScope {
        with(ctx) {
                // =========================================================================
                // FAST HYBRID: Direct NV21 -> RtmPoseOnnxProvider (Halpe26)
                // =========================================================================
                val bufferInfo = MediaCodec.BufferInfo()
                var inputDone = false
                var outputDone = false
                var lastProcessedMs = -1000L

                val idleGate = IdleFrameGate(
                    hadAudio = hadAudio,
                    // [SSOT-01] Disable IdleFrameGate in Offline Video Studio for 100% Cloud frame/One-Euro parity
                    enabled = false,
                    postRollCooldownMs = STUDIO_IDLE_POST_ROLL_COOLDOWN_MS,
                    visualWakeThresholdOverride = if (hadAudio) STUDIO_IDLE_VISUAL_WAKE_AUDIO else STUDIO_IDLE_VISUAL_WAKE_MUTED
                )
                val nv21Buffers = arrayOfNulls<ByteArray>(2)
                var nv21Slot = 0
                var yRowScratch: ByteArray? = null
                var uRowScratch: ByteArray? = null
                var vRowScratch: ByteArray? = null
                val fastHalpe26KptScratch = if (isHalpe26Pipeline) {
                    FloatArray(JumpvexNativeBridge.POSE_ROI_KEYPOINTS_FLOATS)
                } else {
                    null
                }

                data class PendingFastFrame(
                    val poseDeferred: kotlinx.coroutines.Deferred<PoseFrame>,
                    val nv21: ByteArray,
                    val dsW: Int,
                    val dsH: Int,
                    val currentMs: Long,
                    val prevProcMs: Long,
                    val previewBmp: Bitmap?,
                    val wantUiEmit: Boolean,
                    val isHeartbeat: Boolean
                )
                var pendingFrame: PendingFastFrame? = null

                suspend fun drainFastPending(pending: PendingFastFrame) {
                    ensureAudioReady()
                    val poseFrame = pending.poseDeferred.await()
                    val activeH26Mask = if (fastHalpe26KptScratch != null &&
                        activePoseProvider is RtmPoseOnnxProvider &&
                        activePoseProvider.isHalpe26Mode
                    ) {
                        activePoseProvider.copyLastHalpe26Keypoints(fastHalpe26KptScratch)
                    } else {
                        0
                    }
                    poseInferredFrames++
                    sumPoseMs += poseFrame.inferenceMs
                    processCompletedFrame(
                        poseFrame = poseFrame,
                        nv21 = pending.nv21,
                        dsW = pending.dsW,
                        dsH = pending.dsH,
                        currentMs = pending.currentMs,
                        prevProcMs = pending.prevProcMs,
                        previewBmp = pending.previewBmp,
                        wantUiEmit = pending.wantUiEmit,
                        isHeartbeat = pending.isHeartbeat,
                        halpe26KeypointsXyc = if (activeH26Mask != 0) fastHalpe26KptScratch else null,
                        halpe26PresentMask = activeH26Mask
                    )
                }

                var consecutiveTryAgain = 0
                while (!outputDone) {
                    ensureActive()

                    if (!inputDone) {
                        val inIdx = codec.dequeueInputBuffer(5_000L)
                        if (inIdx >= 0) {
                            consecutiveTryAgain = 0
                            val inBuf = codec.getInputBuffer(inIdx)
                            val sampleSize = if (inBuf != null) extractor.readSampleData(inBuf, 0) else -1
                            if (sampleSize < 0) {
                                codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inputDone = true
                            } else {
                                codec.queueInputBuffer(inIdx, 0, sampleSize, extractor.sampleTime, 0)
                                extractor.advance()
                            }
                        }
                    }

                    val outIdx = codec.dequeueOutputBuffer(bufferInfo, 5_000L)
                    if (outIdx >= 0) {
                        consecutiveTryAgain = 0
                        val isEos = (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                        val currentMs = (bufferInfo.presentationTimeUs / 1000L).coerceAtLeast(0L)
                        val shouldProcess = !isEos && bufferInfo.size > 0 && (currentMs - lastProcessedMs >= minFrameStepMs)

                        if (shouldProcess) {
                            val prevProcMs = lastProcessedMs
                            lastProcessedMs = currentMs
                            lastFrameMs = currentMs
                            totalDecodedFrames++

                            val outputImage = runCatching { codec.getOutputImage(outIdx) }.getOrNull()
                            if (outputImage != null) {
                                val dsW: Int
                                val dsH: Int
                                val nv21: ByteArray
                                try {
                                    val imgW = outputImage.width
                                    val imgH = outputImage.height
                                    val dsStep = computeNv21DownsampleStep(imgW, imgH)
                                    dsW = ((imgW / dsStep) and 1.inv()).coerceAtLeast(2)
                                    dsH = ((imgH / dsStep) and 1.inv()).coerceAtLeast(2)
                                    val neededSize = dsW * dsH * 3 / 2

                                    val slotBuf = nv21Buffers[nv21Slot]
                                    nv21 = if (slotBuf != null && slotBuf.size == neededSize) {
                                        slotBuf
                                    } else {
                                        ByteArray(neededSize).also { nv21Buffers[nv21Slot] = it }
                                    }
                                    if (dsStep == 1) {
                                        yuv420ToNv21(outputImage, nv21, dsW, dsH)
                                    } else {
                                        val yBuf = yRowScratch?.takeIf { it.size >= imgW }
                                            ?: ByteArray(imgW).also { yRowScratch = it }
                                        val uvRowNeed = outputImage.planes[1].rowStride.coerceAtLeast(imgW)
                                        val uBuf = uRowScratch?.takeIf { it.size >= uvRowNeed }
                                            ?: ByteArray(uvRowNeed).also { uRowScratch = it }
                                        val vBuf = vRowScratch?.takeIf { it.size >= uvRowNeed }
                                            ?: ByteArray(uvRowNeed).also { vRowScratch = it }
                                        yuv420ToNv21Downsampled(
                                            image = outputImage,
                                            out = nv21,
                                            step = dsStep,
                                            outW = dsW,
                                            outH = dsH,
                                            yRowBuf = yBuf,
                                            uRowBuf = uBuf,
                                            vRowBuf = vBuf
                                        )
                                    }
                                } finally {
                                    runCatching { outputImage.close() }
                                    runCatching { codec.releaseOutputBuffer(outIdx, false) }
                                }

                                pendingFrame?.let {
                                    drainFastPending(it)
                                    pendingFrame = null
                                }

                                val effW = if (isRotated90or270) dsH else dsW
                                val effH = if (isRotated90or270) dsW else dsH
                                val decision = idleGate.evaluate(
                                    timestampMs = currentMs,
                                    yPlane = nv21,
                                    width = dsW,
                                    height = dsH,
                                    audioFlux200Hz = audioFlux200Hz
                                )
                                if (decision == GateDecision.SKIP_IDLE) {
                                    val nowWallMs = System.nanoTime() / 1_000_000L
                                    val wantUiEmit = (nowWallMs - lastUiEmitWallMs >= 120L)
                                    if (wantUiEmit) lastUiEmitWallMs = nowWallMs
                                    val idleFrame = PoseFrame(
                                        landmarks = emptyMap(),
                                        timestampMs = currentMs,
                                        imageWidth = effW,
                                        imageHeight = effH,
                                        isMirrored = false,
                                        capabilities = activePoseProvider.capabilities,
                                        isIdleSkipped = true,
                                        inferenceMs = 0f
                                    )
                                    processCompletedFrame(
                                        poseFrame = idleFrame,
                                        nv21 = nv21,
                                        dsW = dsW,
                                        dsH = dsH,
                                        currentMs = currentMs,
                                        prevProcMs = prevProcMs,
                                        previewBmp = null,
                                        wantUiEmit = wantUiEmit
                                    )
                                    nv21Slot = 1 - nv21Slot
                                } else {
                                    val frameInput = FrameInput(
                                        timestampNs = currentMs * 1_000_000L,
                                        width = effW,
                                        height = effH,
                                        rotationDegrees = rotationDegrees,
                                        isMirrored = false,
                                        bitmap = null,
                                        nv21 = nv21,
                                        rawWidth = dsW,
                                        rawHeight = dsH
                                    )
                                    val poseDeferred = async(Dispatchers.Default) {
                                        NativeRuntimeGuard.withNativeLock("STUDIO_POSE") {
                                            activePoseProvider.detect(frameInput)
                                        }
                                    }

                                    val nowWallMs = System.nanoTime() / 1_000_000L
                                    // Capture only 1 initial thumbnail for finalPreviewBitmap; skip continuous NV21->ARGB preview copies during analysis
                                    val wantPreviewBmp = lastDisplayedBitmap == null
                                    val wantUiEmit = wantPreviewBmp || (nowWallMs - lastUiEmitWallMs >= 120L)
                                    if (wantUiEmit) lastUiEmitWallMs = nowWallMs
                                    val previewBmp = if (wantPreviewBmp) {
                                        lastPreviewBitmapWallMs = nowWallMs
                                        val slotBmp = previewBitmaps[previewBmpSlot]
                                        val (bmp, reusedArr) = nv21ToFastPreviewBitmap(
                                            nv21 = nv21,
                                            width = dsW,
                                            height = dsH,
                                            rotationDegrees = rotationDegrees,
                                            reuseArgb = previewArgbBuffer,
                                            reuseBitmap = slotBmp
                                        )
                                        previewArgbBuffer = reusedArr
                                        if (bmp != null) {
                                            previewBitmaps[previewBmpSlot] = bmp
                                            previewBmpSlot = 1 - previewBmpSlot
                                        }
                                        bmp
                                    } else {
                                        null
                                    }

                                    pendingFrame = PendingFastFrame(
                                        poseDeferred = poseDeferred,
                                        nv21 = nv21,
                                        dsW = dsW,
                                        dsH = dsH,
                                        currentMs = currentMs,
                                        prevProcMs = prevProcMs,
                                        previewBmp = previewBmp,
                                        wantUiEmit = wantUiEmit,
                                        isHeartbeat = decision == GateDecision.HEARTBEAT
                                    )
                                    nv21Slot = 1 - nv21Slot
                                }
                            } else {
                                codec.releaseOutputBuffer(outIdx, false)
                            }
                        } else {
                            codec.releaseOutputBuffer(outIdx, false)
                        }

                        if (isEos) outputDone = true
                    } else if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                        consecutiveTryAgain = 0
                    } else if (outIdx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                        consecutiveTryAgain++
                        if ((inputDone && consecutiveTryAgain >= 400) || consecutiveTryAgain >= 1000) {
                            outputDone = true
                        }
                    }
                }

                pendingFrame?.let {
                    drainFastPending(it)
                    pendingFrame = null
                }
                pass0SkippedFrames = idleGate.totalSkipped
                ensureAudioReady()
        }
    }

    private fun finalizeStudioAnalysis(
        ctx: StudioFinalizeContext,
        checkActive: () -> Unit
    ): VideoAnalysisResult = with(ctx) {
            val finalDur = maxOf(durationMs, lastFrameMs, 1000L)
            metricsTracker.pause(finalDur)

            checkActive()
            // [UI-15] Paket 1: Pro Biomechanical Pose Lock (RTS zero-phase smooth + median bone-length lock + floor clamp)
            if (!usedSidecarFastPath && useHeavyVar && collectedPoses.size >= 2) {
                val lockedPoses = ProBiomechanicalPoseLock.processVideoSequence(collectedPoses)
                if (lockedPoses.size == collectedPoses.size) {
                    var timestampsPreserved = true
                    for (idx in lockedPoses.indices) {
                        if (lockedPoses[idx].timestampMs != collectedPoses[idx].timestampMs) {
                            timestampsPreserved = false
                            break
                        }
                    }
                    if (timestampsPreserved) {
                        for (idx in lockedPoses.indices) {
                            collectedPoses[idx] = lockedPoses[idx]
                        }
                        // Preserve exact Rust Halpe26 24-ch JVF8 features (enableCh12WristOrbit = false)
                        if (!isHalpe26Pipeline && collectedFeatures.size == lockedPoses.size) {
                            val lockedExtractor = KinematicSignalExtractor()
                            for (idx in lockedPoses.indices) {
                                val prevFeat = collectedFeatures[idx]
                                val audioWhip = collectedAudioWhip.getOrElse(idx) { prevFeat.channels[16] }
                                collectedFeatures[idx] = lockedExtractor.extract(
                                    frame = lockedPoses[idx],
                                    audioHpssWhipFlux = audioWhip,
                                    audioLocalMadZ = (audioWhip * 2.5f).coerceIn(0f, 6f),
                                    opticalKneeAnkleEnergy = 0f,
                                    opticalSubFootRopeEnergy = 0f
                                )
                            }
                        }
                    }
                }
            }

            val calibMeta = runCatching {
                context.assets.open("models/model_meta.json").use { ModelCalibrationMeta.fromStream(it) }
            }.getOrDefault(ModelCalibrationMeta())
            val activeW = calibMeta.activeWeight.let { if (it.isFinite()) it.coerceIn(0f, 1f) else 0.55f }
            val baseW = 1f - activeW

            // [AI-10] Compute HPSS sub-band audio & MAD Z-score BEFORE ONNX and sidecar write so ch16/ch17 match extract_poses.py
            val cleanWhipAll = if (hadAudio && audioFlux200Hz.isNotEmpty()) {
                val coinc = NeuralAudioRopeIsolator.isolateSubBandCoincidentSeries(audioFlux200Hz)
                var hasCoinc = false
                for (k in coinc.indices) {
                    if (coinc[k] > 1e-4f) {
                        hasCoinc = true
                        break
                    }
                }
                if (hasCoinc) coinc else NeuralAudioRopeIsolator.isolateCleanWhipSeries(audioFlux200Hz)
            } else {
                FloatArray(0)
            }
            if (!usedSidecarFastPath && cleanWhipAll.isNotEmpty() && collectedFeatures.isNotEmpty()) {
                val madZAll = computeSeriesMadZ(cleanWhipAll)
                // [SIG-11] O(N + M) zero-GC two-pointer window max over monotonic audioFlux200Hz
                val fluxN = min(audioFlux200Hz.size, min(cleanWhipAll.size, madZAll.size))
                var fluxPtr = 0
                var prevFeatTs = Long.MIN_VALUE
                for (idx in collectedFeatures.indices) {
                    val tsMs = collectedFeatures[idx].timestampMs
                    val loTs = tsMs - 15L
                    val hiTs = tsMs + 15L
                    if (tsMs < prevFeatTs) {
                        fluxPtr = lowerBoundFluxIndex(audioFlux200Hz, fluxN, loTs)
                    } else {
                        while (fluxPtr < fluxN && audioFlux200Hz[fluxPtr].timestampMs < loTs) {
                            fluxPtr++
                        }
                    }
                    prevFeatTs = tsMs
                    var wBest = 0f
                    var zBest = Float.NEGATIVE_INFINITY
                    var hasZ = false
                    var k = fluxPtr
                    while (k < fluxN && audioFlux200Hz[k].timestampMs <= hiTs) {
                        val w = cleanWhipAll[k]
                        val z = madZAll[k]
                        if (w.isFinite() && w > wBest) wBest = w
                        if (z.isFinite() && z > zBest) {
                            zBest = z
                            hasZ = true
                        }
                        k++
                    }
                    collectedFeatures[idx].channels[16] = wBest.coerceIn(0f, 4f)
                    collectedFeatures[idx].channels[17] = if (hasZ) zBest.coerceIn(-2f, 6f) else 0f
                }
            }
            if (!usedSidecarFastPath && !telemetryCapReached && !proPrecisionEnabled && !flipTtaEnabled &&
                !effectiveShuffle && collectedFeatures.isNotEmpty()
            ) {
                SidecarTelemetryCache.writeSidecar(
                    targetFile = sidecarFile,
                    features = collectedFeatures,
                    fingerprint = videoFingerprint,
                    pipelineFingerprint = pipelineFingerprint
                )
                if (collectedPoses.isNotEmpty()) {
                    SidecarPoseCache.write(
                        targetFile = poseCacheFile,
                        poses = collectedPoses,
                        fingerprint = videoFingerprint,
                        pipelineFingerprint = pipelineFingerprint
                    )
                }
            }

            var studioOnnxPrimaryLoaded = false
            var onnxInputFeatures: List<FeatureFrame> = collectedFeatures
            var onnxTemporals: List<TemporalOutput> = emptyList()
            checkActive()
            var studioGlobalGateProb: Float? = null
            val onnxStageStartNs = if (DevBlackBox.isEnabled) System.nanoTime() else 0L
            val biNeuralPreds = if (!effectiveShuffle && useHeavyVar && collectedFeatures.isNotEmpty() &&
                (collectedPoses.isNotEmpty() || usedSidecarFastPath)
            ) {
                NativeRuntimeGuard.withNativeLock("STUDIO_ONNX") {
                    runCatching {
                        val topoOnnx = acquireTopologyAwareOnnxRunner(calibMeta, ortIntraThreads)
                        val fallbackOnnx = if (topoOnnx == null) acquireReusableOnnxCore(calibMeta) else null
                        val hasOnnx = topoOnnx != null ||
                            (fallbackOnnx != null && !fallbackOnnx.isClosed && fallbackOnnx.loadStatus.loaded &&
                                fallbackOnnx.matchesSchemaHash(calibMeta.channelSchemaSha256))
                        if (hasOnnx) {
                            // [AI-10] Resample 60 FPS / 24 FPS / VFR videos onto fixed 33.3 ms (30 FPS) grid
                            onnxInputFeatures = KinematicSignalExtractor.resampleSequenceTo30Fps(collectedFeatures)
                            onnxTemporals = if (topoOnnx != null) {
                                val res = topoOnnx.analyzeSequence(onnxInputFeatures)
                                studioGlobalGateProb = topoOnnx.lastGlobalGateProb
                                res
                            } else {
                                val res = fallbackOnnx!!.analyzeSequence(onnxInputFeatures)
                                studioGlobalGateProb = fallbackOnnx.lastGlobalGateProb
                                res
                            }
                            if (onnxTemporals.isNotEmpty() &&
                                onnxTemporals.size == onnxInputFeatures.size &&
                                !onnxTemporals[0].isDegradedFallback
                            ) {
                                studioOnnxPrimaryLoaded = true
                                if (collectedPoses.isNotEmpty()) {
                                    val fluxN = min(audioFlux200Hz.size, cleanWhipAll.size)
                                    var fluxCursor = 0
                                    var prevPoseTs = Long.MIN_VALUE
                                    Array(collectedPoses.size) { idx ->
                                        val tsMs = collectedPoses[idx].timestampMs
                                        val tIdx = findNearestFeatureIndex(onnxInputFeatures, tsMs)
                                        val t = onnxTemporals[tIdx]
                                        val whip = if (fluxN > 0) {
                                            val loTs = tsMs - 15L
                                            val hiTs = tsMs + 15L
                                            if (tsMs < prevPoseTs) {
                                                fluxCursor = lowerBoundFluxIndex(audioFlux200Hz, fluxN, loTs)
                                            } else {
                                                while (fluxCursor < fluxN && audioFlux200Hz[fluxCursor].timestampMs < loTs) {
                                                    fluxCursor++
                                                }
                                            }
                                            prevPoseTs = tsMs
                                            var best = 0f
                                            var k = fluxCursor
                                            while (k < fluxN && audioFlux200Hz[k].timestampMs <= hiTs) {
                                                val v = cleanWhipAll[k]
                                                if (v.isFinite() && v > best) best = v
                                                k++
                                            }
                                            best
                                        } else {
                                            collectedAudioWhip.getOrElse(idx) { 0f }
                                        }
                                        NeuralFramePrediction(
                                            jumpPeakProb = t.pJump,
                                            activeSkippingProb = t.pActive,
                                            combinedVarProb = (t.pJump * (baseW + activeW * t.pActive)).coerceIn(0f, 1f),
                                            cleanWhipEnergy = whip
                                        )
                                    }
                                } else {
                                    Array(onnxTemporals.size) { idx ->
                                        val t = onnxTemporals[idx]
                                        NeuralFramePrediction(
                                            jumpPeakProb = t.pJump,
                                            activeSkippingProb = t.pActive,
                                            combinedVarProb = (t.pJump * (baseW + activeW * t.pActive)).coerceIn(0f, 1f),
                                            cleanWhipEnergy = onnxInputFeatures[idx].channels[16]
                                        )
                                    }
                                }
                            } else if (collectedPoses.isNotEmpty()) {
                                NeuralVarEngine.evaluateOfflineSequence(collectedPoses, audioFlux200Hz, context)
                            } else {
                                null
                            }
                        } else if (collectedPoses.isNotEmpty()) {
                            NeuralVarEngine.evaluateOfflineSequence(collectedPoses, audioFlux200Hz, context)
                        } else {
                            null
                        }
                    }.getOrElse {
                        studioOnnxPrimaryLoaded = false
                        if (collectedPoses.isNotEmpty()) {
                            NeuralVarEngine.evaluateOfflineSequence(collectedPoses, audioFlux200Hz, context)
                        } else {
                            null
                        }
                    }
                }
            } else {
                null
            }
            var onnxSubFramePeaks: List<Double>? = null
            var neuralTripCount = 0
            if (!effectiveShuffle && biNeuralPreds != null &&
                (collectedPoses.size == biNeuralPreds.size || (studioOnnxPrimaryLoaded && usedSidecarFastPath))
            ) {
                val resolvedTimestamps: List<Long>? = if (!effectiveShuffle && studioOnnxPrimaryLoaded && onnxTemporals.size == onnxInputFeatures.size) {
                    // [AI-19] Primary Heavy VAR counter: Zero-GC 2-State Viterbi HMM Session Gate +
                    // Cadence-Aware Semi-Markov DP Decoder bound to Studio PhysicalScaleCalibrator.
                    val studioScaleCalibrator = PhysicalScaleCalibrator()
                    if (collectedPoses.isNotEmpty()) {
                        for (idx in collectedPoses.indices) {
                            val pf = collectedPoses[idx]
                            if (pf.imageHeight <= 0) continue
                            val isGrounded = idx >= collectedFeatures.size || collectedFeatures[idx].channels[0] <= 0.08f
                            val lSh = pf.landmarks[BodyLandmark.LEFT_SHOULDER]
                            val rSh = pf.landmarks[BodyLandmark.RIGHT_SHOULDER]
                            val lHip = pf.landmarks[BodyLandmark.LEFT_HIP]
                            val rHip = pf.landmarks[BodyLandmark.RIGHT_HIP]
                            val lKn = pf.landmarks[BodyLandmark.LEFT_KNEE]
                            val rKn = pf.landmarks[BodyLandmark.RIGHT_KNEE]
                            val lAnk = pf.landmarks[BodyLandmark.LEFT_ANKLE]
                            val rAnk = pf.landmarks[BodyLandmark.RIGHT_ANKLE]
                            val usedRigidBones = if (
                                (lSh != null || rSh != null) &&
                                (lHip != null || rHip != null) &&
                                (lKn != null || rKn != null) &&
                                (lAnk != null || rAnk != null)
                            ) {
                                val shX = if (lSh != null && rSh != null) 0.5f * (lSh.x + rSh.x) else (lSh ?: rSh)!!.x
                                val shY = if (lSh != null && rSh != null) 0.5f * (lSh.y + rSh.y) else (lSh ?: rSh)!!.y
                                val shV = if (lSh != null && rSh != null) min(lSh.confidence, rSh.confidence) else (lSh ?: rSh)!!.confidence
                                val hipX = if (lHip != null && rHip != null) 0.5f * (lHip.x + rHip.x) else (lHip ?: rHip)!!.x
                                val hipY = if (lHip != null && rHip != null) 0.5f * (lHip.y + rHip.y) else (lHip ?: rHip)!!.y
                                val hipV = if (lHip != null && rHip != null) min(lHip.confidence, rHip.confidence) else (lHip ?: rHip)!!.confidence
                                val knX = if (lKn != null && rKn != null) 0.5f * (lKn.x + rKn.x) else (lKn ?: rKn)!!.x
                                val knY = if (lKn != null && rKn != null) 0.5f * (lKn.y + rKn.y) else (lKn ?: rKn)!!.y
                                val knV = if (lKn != null && rKn != null) min(lKn.confidence, rKn.confidence) else (lKn ?: rKn)!!.confidence
                                val ankX = if (lAnk != null && rAnk != null) 0.5f * (lAnk.x + rAnk.x) else (lAnk ?: rAnk)!!.x
                                val ankY = if (lAnk != null && rAnk != null) 0.5f * (lAnk.y + rAnk.y) else (lAnk ?: rAnk)!!.y
                                val ankV = if (lAnk != null && rAnk != null) min(lAnk.confidence, rAnk.confidence) else (lAnk ?: rAnk)!!.confidence
                                studioScaleCalibrator.observeRigidBonesFrame(
                                    shoulderMidX = shX,
                                    shoulderMidY = shY,
                                    shoulderVis = shV,
                                    hipMidX = hipX,
                                    hipMidY = hipY,
                                    hipVis = hipV,
                                    kneeMidX = knX,
                                    kneeMidY = knY,
                                    kneeVis = knV,
                                    ankleMidX = ankX,
                                    ankleMidY = ankY,
                                    ankleVis = ankV,
                                    imageHeightPx = pf.imageHeight,
                                    timestampNs = pf.timestampMs * 1_000_000L,
                                    isGrounded = isGrounded
                                )
                            } else {
                                false
                            }
                            if (!usedRigidBones && isGrounded) {
                                val nose = pf.landmarks[BodyLandmark.NOSE]
                                if (nose != null && (lAnk != null || rAnk != null)) {
                                    val ankY = if (lAnk != null && rAnk != null) 0.5f * (lAnk.y + rAnk.y) else (lAnk ?: rAnk)!!.y
                                    studioScaleCalibrator.observeStandingFrame(
                                        noseY = nose.y,
                                        ankleMidY = ankY,
                                        imageHeightPx = pf.imageHeight,
                                        timestampNs = pf.timestampMs * 1_000_000L
                                    )
                                }
                            }
                        }
                    }
                    val studioDecoder = StandardSkipDecoder(
                        scaleCalibrator = if (studioScaleCalibrator.isLocked) studioScaleCalibrator else null
                    )
                    val decoded = studioDecoder.decodeOfflineSequence(
                        features = onnxInputFeatures,
                        temporals = onnxTemporals,
                        scoreThreshold = calibMeta.threshold,
                        activeWeight = activeW,
                        minRefractoryMs = calibMeta.minRefractoryMs,
                        minWristActivity = calibMeta.minWristActivity,
                        minKinematicLift = calibMeta.minKinematicLift,
                        minHipLift = calibMeta.minHipLift,
                        minDistalConf = calibMeta.minDistalConf
                    )
                    val onnxPeaks = ArrayList<Long>(decoded.size)
                    val subPeaks = ArrayList<Double>(decoded.size)
                    for (ev in decoded) {
                        if (ev.isTrip) {
                            neuralTripCount++
                        } else {
                            onnxPeaks.add(ev.timestampMs)
                            subPeaks.add(ev.subFrameTimestampMs)
                        }
                    }
                    if (DevBlackBox.isEnabled) {
                        val onnxWallMs = if (onnxStageStartNs > 0L) (System.nanoTime() - onnxStageStartNs) / 1_000_000L else 0L
                        DevBlackBox.log(
                            pipe = "STUDIO",
                            event = "onnx_decoder_formula",
                            details = mapOf(
                                "onnxLoaded" to studioOnnxPrimaryLoaded,
                                "onnxMs" to onnxWallMs,
                                "ortThreads" to ortIntraThreads,
                                "inFrames" to onnxInputFeatures.size,
                                "outTemp" to onnxTemporals.size,
                                "globalGateProb" to (studioGlobalGateProb ?: -1f),
                                "gateThr" to calibMeta.studioGlobalGateThreshold,
                                "scaleLocked" to studioScaleCalibrator.isLocked,
                                "decodedJumps" to onnxPeaks.size,
                                "decodedTrips" to neuralTripCount,
                                "thr" to calibMeta.threshold,
                                "activeW" to activeW,
                                "minRefrMs" to calibMeta.minRefractoryMs,
                                "minKinLift" to calibMeta.minKinematicLift,
                                "minHipLift" to calibMeta.minHipLift,
                                "minDistalConf" to calibMeta.minDistalConf,
                                "minWristAct" to calibMeta.minWristActivity
                            )
                        )
                        if (neuralTripCount > 0) {
                            val tripSummary = StringBuilder()
                            var loggedTrips = 0
                            for (ev in decoded) {
                                if (!ev.isTrip) continue
                                if (loggedTrips >= 40) break
                                if (loggedTrips > 0) tripSummary.append(';')
                                tripSummary.append(ev.timestampMs).append(':')
                                    .append(String.format(java.util.Locale.US, "%.2f", ev.confidence)).append(':')
                                    .append(String.format(java.util.Locale.US, "%.3f", ev.jumpAmplitude)).append(':')
                                    .append(ev.flightMs)
                                loggedTrips++
                            }
                            DevBlackBox.log(
                                pipe = "STUDIO",
                                event = "decoder_trip_detail",
                                details = mapOf(
                                    "totalTrips" to neuralTripCount,
                                    "shown" to loggedTrips,
                                    "fmt" to "tMs:conf:amp:flightMs",
                                    "items" to tripSummary.toString()
                                )
                            )
                        }
                        if (onnxInputFeatures.isNotEmpty()) {
                            val chCount = FeatureFrame.NUM_CHANNELS
                            val chMin = FloatArray(chCount) { Float.POSITIVE_INFINITY }
                            val chMax = FloatArray(chCount) { Float.NEGATIVE_INFINITY }
                            val chSum = DoubleArray(chCount)
                            var nonFiniteCount = 0
                            var distalSum = 0.0
                            for (ff in onnxInputFeatures) {
                                distalSum += ff.meanDistalConf
                                val arr = ff.channels
                                val lim = minOf(chCount, arr.size)
                                for (c in 0 until lim) {
                                    val v = arr[c]
                                    if (v.isFinite()) {
                                        if (v < chMin[c]) chMin[c] = v
                                        if (v > chMax[c]) chMax[c] = v
                                        chSum[c] += v
                                    } else {
                                        nonFiniteCount++
                                    }
                                }
                            }
                            val nF = onnxInputFeatures.size.coerceAtLeast(1)
                            val statsSb = StringBuilder(chCount * 20)
                            for (c in 0 until chCount) {
                                if (c > 0) statsSb.append(';')
                                val mn = if (chMin[c].isFinite()) chMin[c] else 0f
                                val mx = if (chMax[c].isFinite()) chMax[c] else 0f
                                val av = (chSum[c] / nF).toFloat()
                                statsSb.append("c").append(c).append('=')
                                    .append(String.format(java.util.Locale.US, "%.2f/%.2f/%.2f", mn, av, mx))
                            }
                            DevBlackBox.log(
                                pipe = "AI",
                                event = "feature_24ch_stats",
                                details = mapOf(
                                    "frames" to onnxInputFeatures.size,
                                    "nonFinite" to nonFiniteCount,
                                    "meanDistalConf" to (distalSum / nF).toFloat(),
                                    "fmt" to "min/mean/max",
                                    "channels" to statsSb.toString()
                                )
                            )
                        }
                    }
                    if (subPeaks.isNotEmpty()) onnxSubFramePeaks = subPeaks
                    onnxPeaks
                } else if (!effectiveShuffle && collectedPoses.size == biNeuralPreds.size) {
                    val rescuedTimes = NeuralVarEngine.rescueMissedRhythmicJumps(collectedPoses, biNeuralPreds, jumpTimestamps)
                    if (rescuedTimes.isNotEmpty()) (jumpTimestamps + rescuedTimes).sorted() else null
                } else {
                    null
                }

                if (resolvedTimestamps != null) {
                    val oldEvents = telemetryEvents.toList()
                    val cappedEndMs = if (telemetryCapReached && collectedFeatures.isNotEmpty()) {
                        collectedFeatures.last().timestampMs
                    } else {
                        Long.MAX_VALUE
                    }
                    val mergedTimestamps = if (telemetryCapReached) {
                        val tailTs = oldEvents.asSequence()
                            .map { it.timestampMs }
                            .filter { it > cappedEndMs }
                            .toList()
                        if (tailTs.isNotEmpty()) (resolvedTimestamps + tailTs).sorted() else resolvedTimestamps
                    } else {
                        resolvedTimestamps
                    }
                    metricsTracker.reset()
                    metricsTracker.start(0L)
                    jumpTimestamps.clear()
                    telemetryEvents.clear()
                    // [SIG-11] O(M + K) two-pointer matching against oldEvents + Studio ONNX trick logits wiring
                    var oldPtr = 0
                    val oldN = oldEvents.size
                    var onnxPtr = 0
                    val onnxN = min(onnxInputFeatures.size, onnxTemporals.size)
                    var prevEvTsMs = -1L
                    for (tEv in mergedTimestamps) {
                        val cycleDtMs = if (prevEvTsMs > 0L) (tEv - prevEvTsMs) else -1L
                        prevEvTsMs = tEv
                        metricsTracker.recordJump(tEv)
                        jumpTimestamps.add(tEv)
                        var fallbackMove = KineticMove.REGULAR
                        var matchedFlightMs = -1L
                        if (oldN > 0) {
                            while (oldPtr + 1 < oldN &&
                                abs(oldEvents[oldPtr + 1].timestampMs - tEv) <= abs(oldEvents[oldPtr].timestampMs - tEv)
                            ) {
                                oldPtr++
                            }
                            if (abs(oldEvents[oldPtr].timestampMs - tEv) <= 180L) {
                                fallbackMove = oldEvents[oldPtr].move
                                if (oldEvents[oldPtr].flightMs > 0L) {
                                    matchedFlightMs = oldEvents[oldPtr].flightMs
                                }
                            }
                        }
                        val matchedMove = if (studioOnnxPrimaryLoaded && onnxN > 0) {
                            while (onnxPtr + 1 < onnxN &&
                                abs(onnxInputFeatures[onnxPtr + 1].timestampMs - tEv) <= abs(onnxInputFeatures[onnxPtr].timestampMs - tEv)
                            ) {
                                onnxPtr++
                            }
                            resolveStudioOnnxMove(onnxTemporals[onnxPtr], fallbackMove, cycleDtMs, matchedFlightMs)
                        } else {
                            fallbackMove
                        }
                        telemetryEvents.add(
                            VideoTelemetryEvent(
                                timestampMs = tEv,
                                jumpNumber = metricsTracker.jumpCount,
                                currentRpm = metricsTracker.getCurrentRpm(tEv),
                                currentStreak = metricsTracker.getActiveStreak(tEv),
                                move = matchedMove,
                                calories = metricsTracker.estimatedCalories,
                                flightMs = if (matchedFlightMs > 0L) matchedFlightMs else 0L
                            )
                        )
                    }
                    metricsTracker.pause(finalDur)
                }

                if (!effectiveShuffle) {
                    checkActive()
                    val poseSignalProb = if (onnxTemporals.isNotEmpty()) {
                        var sumTop = 0f
                        var cnt = 0
                        for (t in onnxTemporals) {
                            val sc = (t.pJump * (baseW + activeW * t.pActive)).coerceIn(0f, 1f)
                            if (sc >= 0.15f) {
                                sumTop += sc
                                cnt++
                            }
                        }
                        if (cnt > 0) (sumTop / cnt).coerceIn(0f, 1f) else if (jumpTimestamps.isNotEmpty()) 0.65f else 0.10f
                    } else {
                        if (jumpTimestamps.isNotEmpty()) 0.65f else 0.10f
                    }

                    val cachedVar = if (usedSidecarFastPath) {
                        MiniVarCacheStore.read(
                            file = miniVarCacheFile,
                            poseProb = poseSignalProb,
                            meta = calibMeta,
                            globalGateProb = studioGlobalGateProb,
                            expectedFingerprint = videoFingerprint
                        )
                    } else {
                        null
                    }
                    miniVarSummary = if (cachedVar != null) {
                        miniVarPcmBuf = null
                        cachedVar
                    } else {
                        if (!miniVarAudioFed) {
                            miniVarAudioFed = true
                            val rawBuf = miniVarPcmBuf
                            miniVarPcmBuf = null
                            if (hadAudio && rawBuf != null && miniVarPcmLen >= MiniVarEvidenceCollector.AUDIO_SR / 2) {
                                miniVarCollector.observeAudioSamples16k(rawBuf.copyOf(miniVarPcmLen), hadAudio)
                            }
                        }
                        if (hadAudio && audioFlux200Hz.isNotEmpty()) {
                            var peakFlux = 0f
                            var sumSqFlux = 0.0
                            for (sample in audioFlux200Hz) {
                                val v = abs(sample.wideHigh)
                                if (v > peakFlux) peakFlux = v
                                sumSqFlux += v.toDouble() * v.toDouble()
                            }
                            val rmsFlux = kotlin.math.sqrt(sumSqFlux / audioFlux200Hz.size.coerceAtLeast(1)).toFloat()
                            val crest = if (rmsFlux > 1e-5f) peakFlux / rmsFlux else 0f
                            miniVarCollector.observeAudioEnvelopeFallback(rmsFlux, crest, hadAudio)
                        }
                        val (handleProb, whipProb) = if (calibMeta.miniVarEnabled) {
                            checkActive()
                            // [AI-21] Close Studio ONNX (2.5 MB) before loading Mini-VAR Eyes (4.0 MB) on 4 GB RAM devices
                            releaseStudioSession()
                            NativeRuntimeGuard.withNativeLock("STUDIO_MINIVAR_ONNX") {
                                val hProb = MiniVarOnnxRunner.inferHandleProb(
                                    context,
                                    miniVarCollector.snapshotCrops(),
                                    intraOpThreads = ortIntraThreads
                                )
                                val wProb = MiniVarOnnxRunner.inferAudioWhipProb(
                                    context,
                                    miniVarCollector.snapshotAudioSpecs(),
                                    intraOpThreads = ortIntraThreads
                                )
                                Pair(hProb, wProb)
                            }
                        } else {
                            Pair(null, null)
                        }
                        val evaluated = MiniVarDecisionGate.evaluate(
                            poseProb = poseSignalProb,
                            handleProb = handleProb,
                            eyeScaleConfidence = miniVarCollector.meanEyeScaleConfidence(),
                            whipProb = whipProb,
                            audioConfidence = miniVarCollector.audioConfidence(),
                            meta = calibMeta,
                            cropsSampled = miniVarCollector.cropCount(),
                            audioWindowsSampled = miniVarCollector.audioWindowCount(),
                            usedCache = false,
                            globalGateProb = studioGlobalGateProb
                        )
                        if (!usedSidecarFastPath && !telemetryCapReached) {
                            if (evaluated.hasEyes || evaluated.hasEars || hasMiniVarModels) {
                                sidecarDir.mkdirs()
                                MiniVarCacheStore.write(miniVarCacheFile, evaluated, videoFingerprint)
                            }
                        }
                        evaluated
                    }

                    if (miniVarSummary.ropelessVeto) {
                        if (jumpTimestamps.isNotEmpty()) {
                            metricsTracker.reset()
                            metricsTracker.start(0L)
                            jumpTimestamps.clear()
                            telemetryEvents.clear()
                            metricsTracker.pause(finalDur)
                        }
                        neuralTripCount = 0
                        visualPassTimestamps.clear()
                    }
                }
            }
            val totalJumpsFinal = metricsTracker.jumpCount
            val activeSpanMs = if (jumpTimestamps.size >= 4) {
                (jumpTimestamps.last() - jumpTimestamps.first() + 500L).coerceIn(1_000L, finalDur)
            } else {
                finalDur
            }
            val avgRpmFinal = if (totalJumpsFinal > 0) (totalJumpsFinal * 60_000.0 / activeSpanMs).roundToInt() else 0
            val peakRpm = metricsTracker.peakRpm
            val finalMoveCounts = if (telemetryEvents.isNotEmpty()) {
                val counts = LinkedHashMap<KineticMove, Int>()
                for (ev in telemetryEvents) {
                    counts[ev.move] = (counts[ev.move] ?: 0) + 1
                }
                counts
            } else if (totalJumpsFinal == 0) {
                emptyMap()
            } else {
                kineticTrickCoach.snapshotMoveCounts()
            }
            val visPassArr = visualPassTimestamps.toLongArray()

            val baseRichSeries = RopeAngularVelocityEngine.buildTelemetrySeries(
                durationMs = finalDur,
                poseFrames = collectedPoses,
                audioFlux = audioFlux200Hz,
                telemetryEvents = telemetryEvents,
                neuralPredictions = biNeuralPreds,
                visualPassTimestampsMs = visPassArr
            )
            val jumpSubMs = onnxSubFramePeaks ?: jumpTimestamps.map { it.toDouble() }
            val r2lSummary = RopeToLandingEstimator.computeLatencies(
                poses = collectedPoses,
                audioFlux200Hz = audioFlux200Hz,
                jumpTimestampsMs = jumpSubMs
            )
            val richSeries = baseRichSeries.copy(
                meanRopeToLandingMs = r2lSummary.meanLatencyMs,
                medianRopeToLandingMs = r2lSummary.medianLatencyMs,
                ropeToLandingSamplesMs = r2lSummary.perJumpLatencyMs
            )

            if (usedSidecarFastPath && audioFlux100Hz.isNotEmpty()) {
                beatSyncEngine.updateFromAudio(audioFlux100Hz, audioFlux100Hz.last().timestampMs)
                for (tJump in jumpTimestamps) {
                    beatSyncEngine.recordMoveOnBeat(tJump)
                }
            }
            val formSnap = kineticTrickCoach.currentFormSnapshot()
            val finalBeatSnap = beatSyncEngine.snapshot()
            val (hlStart, hlEnd, hlSummary) = computePeakHighlightWindow(jumpTimestamps, finalDur)
            val activeEngineName = when {
                effectiveShuffle -> "Shuffle-VAR-v22 (${resolvedCaps.backendName})"
                useHeavyVar -> "Heavy-VAR-v22 (${resolvedCaps.backendName})"
                else -> "Fast-Hybrid-v22 (${resolvedCaps.backendName})"
            }
            val finalTrips = when {
                miniVarSummary.ropelessVeto -> 0
                studioOnnxPrimaryLoaded -> neuralTripCount
                else -> max(fusionEngine.totalTrips, neuralTripCount)
            }
            val wallTimeMs = ((System.nanoTime() - wallStartNs) / 1_000_000L).coerceAtLeast(1L)
            val realtimeFactor = wallTimeMs.toFloat() / finalDur.toFloat()
            val meanPoseMs = if (poseInferredFrames > 0) sumPoseMs / poseInferredFrames else 0f

            videoLogger?.recordFinalSummary(
                activeEngine = activeEngineName,
                finalJumps = totalJumpsFinal,
                avgRpm = avgRpmFinal,
                peakRpm = peakRpm,
                trips = finalTrips,
                visualRopePasses = visPassArr.size,
                neuralConfPct = richSeries.meanNeuralConfidencePct,
                poseBackend = resolvedCaps.backendName,
                gpuFallbackReason = resolvedCaps.fallbackReason,
                sourceFps = sourceFps,
                poseStrided = poseStrided,
                totalDecodedFrames = totalDecodedFrames,
                pass0SkippedFrames = pass0SkippedFrames,
                poseInferredFrames = poseInferredFrames,
                meanPoseMs = meanPoseMs,
                wallTimeMs = wallTimeMs,
                realtimeFactor = realtimeFactor
            )
            val savedLogPath = videoLogger?.autoSaveToDebugFolder(context)
            val savedLogFile = videoLogger?.exportToFile(context)
            DevBlackBox.log(
                pipe = "STUDIO",
                event = "analysis_complete",
                details = mapOf(
                    "file" to fileName,
                    "durMs" to finalDur,
                    "rotDeg" to rotationDegrees,
                    "tier" to precisionTier.name,
                    "mode" to studioMode.name,
                    "backend" to resolvedCaps.backendName,
                    "gpuFallback" to resolvedCaps.fallbackReason,
                    "sidecarHit" to usedSidecarFastPath,
                    "strided" to poseStrided,
                    "decoded" to totalDecodedFrames,
                    "idleSkipped" to pass0SkippedFrames,
                    "poseInferred" to poseInferredFrames,
                    "meanPoseMs" to meanPoseMs,
                    "wallMs" to wallTimeMs,
                    "rtf" to realtimeFactor,
                    "jumps" to totalJumpsFinal,
                    "trips" to finalTrips,
                    "mvStatus" to miniVarSummary.status.name,
                    "mvVeto" to miniVarSummary.ropelessVeto,
                    "mvReason" to miniVarSummary.vetoReason,
                    "pPose" to miniVarSummary.poseProb,
                    "pEyes" to miniVarSummary.handleProb,
                    "cEyes" to miniVarSummary.eyeScaleConfidence,
                    "crops" to miniVarSummary.cropsSampled,
                    "pEars" to miniVarSummary.whipProb,
                    "cEars" to miniVarSummary.audioConfidence,
                    "hadAudio" to hadAudio,
                    "audioWins" to miniVarSummary.audioWindowsSampled,
                    "mvCached" to miniVarSummary.usedCache,
                    "gateProb" to miniVarSummary.globalGateProb,
                    "heapMb" to ((Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) / (1024L * 1024L)),
                    "nativeMb" to (android.os.Debug.getNativeHeapAllocatedSize() / (1024L * 1024L))
                ),
                urgentFlush = true
            )
            if (DevBlackBox.isEnabled) {
                val moveCountsStr = finalMoveCounts.entries.joinToString(",") { "${it.key.name}:${it.value}" }
                val trickSb = StringBuilder()
                var trickShown = 0
                var nonRegularTotal = 0
                for (ev in telemetryEvents) {
                    if (ev.move == KineticMove.REGULAR) continue
                    nonRegularTotal++
                    if (trickShown < 60) {
                        if (trickShown > 0) trickSb.append(';')
                        trickSb.append(ev.timestampMs).append(':')
                            .append(ev.jumpNumber).append(':')
                            .append(ev.move.name).append(':')
                            .append(ev.currentRpm)
                        trickShown++
                    }
                }
                DevBlackBox.log(
                    pipe = "STUDIO",
                    event = "tricks_breakdown",
                    details = mapOf(
                        "totalEvents" to telemetryEvents.size,
                        "nonRegularTotal" to nonRegularTotal,
                        "shown" to trickShown,
                        "moveCounts" to moveCountsStr,
                        "fmt" to "tMs:jump:move:rpm",
                        "items" to trickSb.toString()
                    )
                )
                val tripZoneSb = StringBuilder()
                var tripZonesTotal = 0
                var tripZonesShown = 0
                for (pt in richSeries.points) {
                    if (!pt.isTripZone) continue
                    tripZonesTotal++
                    if (tripZonesShown < 40) {
                        if (tripZonesShown > 0) tripZoneSb.append(';')
                        tripZoneSb.append(pt.timeMs).append(':')
                            .append(String.format(java.util.Locale.US, "%.2f", pt.stepSps)).append(':')
                            .append(String.format(java.util.Locale.US, "%.2f", pt.ropeRps)).append(':')
                            .append(String.format(java.util.Locale.US, "%.2f", pt.whipEnergy)).append(':')
                            .append(if (pt.visualRopePass) 1 else 0).append(':')
                            .append(String.format(java.util.Locale.US, "%.2f", pt.neuralVarProb))
                        tripZonesShown++
                    }
                }
                DevBlackBox.log(
                    pipe = "STUDIO",
                    event = "trip_zones_detail",
                    details = mapOf(
                        "points" to richSeries.points.size,
                        "tripZonesTotal" to tripZonesTotal,
                        "shown" to tripZonesShown,
                        "peakStepSps" to richSeries.peakStepSps,
                        "peakRopeRps" to richSeries.peakRopeRps,
                        "visPasses" to visPassArr.size,
                        "neuralConfPct" to richSeries.meanNeuralConfidencePct,
                        "r2lMeanMs" to (if (richSeries.meanRopeToLandingMs.isFinite()) richSeries.meanRopeToLandingMs else -1f),
                        "r2lMedianMs" to (if (richSeries.medianRopeToLandingMs.isFinite()) richSeries.medianRopeToLandingMs else -1f),
                        "fmt" to "tMs:stepSps:ropeRps:whip:vis:neural",
                        "items" to tripZoneSb.toString()
                    )
                )
                DevBlackBox.logWriterStats("STUDIO")
            }

            val result = VideoAnalysisResult(
                fileName = fileName,
                durationMs = finalDur,
                jumpCount = totalJumpsFinal,
                averageRpm = avgRpmFinal,
                peakRpm = peakRpm,
                estimatedCalories = metricsTracker.estimatedCalories,
                bestStreak = metricsTracker.bestStreak,
                trips = finalTrips,
                pllBridged = fusionEngine.totalPllBridged,
                style = fusionEngine.latestStyle,
                fingerprint = fusionEngine.currentFingerprint(),
                hadAudioTrack = hadAudio,
                finalPreviewBitmap = lastDisplayedBitmap,
                sourceUri = uri,
                formScore = formSnap.overallScore,
                formTip = formSnap.coachingTip,
                detectedBpm = finalBeatSnap.detectedBpm,
                beatSyncScore = finalBeatSnap.beatSyncScore,
                comboCount = if (miniVarSummary.ropelessVeto) 0 else kineticTrickCoach.comboCount,
                moveCounts = finalMoveCounts,
                telemetryEvents = telemetryEvents,
                telemetrySeries = richSeries,
                plyometrics = plyometricAnalyzer.snapshot(),
                poseFrames = collectedPoses,
                featureFrames = collectedFeatures,
                studioMode = studioMode,
                precisionTier = precisionTier,
                visualPassTimestampsMs = visPassArr,
                highlightStartMs = hlStart,
                highlightEndMs = hlEnd,
                highlightSummary = hlSummary,
                savedDebugLogPath = savedLogPath,
                debugLogFile = savedLogFile,
                miniVar = miniVarSummary
            )
            result
    }

    private fun computePeakHighlightWindow(
        jumpTimestamps: List<Long>,
        totalDurationMs: Long
    ): Triple<Long, Long, String> {
        if (jumpTimestamps.size < 3 || totalDurationMs <= 2000L) {
            return Triple(0L, 0L, "")
        }
        val windowMs = minOf(10_000L, totalDurationMs)
        var left = 0
        var bestCount = 0
        var bestStartMs = 0L

        for (right in jumpTimestamps.indices) {
            while (jumpTimestamps[right] - jumpTimestamps[left] > windowMs) {
                left++
            }
            val count = right - left + 1
            if (count > bestCount) {
                bestCount = count
                bestStartMs = (jumpTimestamps[left] - 600L).coerceAtLeast(0L)
            }
        }
        val bestEndMs = (bestStartMs + windowMs).coerceAtMost(totalDurationMs)
        val actualDurSec = ((bestEndMs - bestStartMs).coerceAtLeast(1000L)) / 1000.0
        val burstRpm = (bestCount * 60.0 / actualDurSec).roundToInt()
        val startFmt = formatShortTime(bestStartMs)
        val endFmt = formatShortTime(bestEndMs)
        return Triple(bestStartMs, bestEndMs, "$startFmt–$endFmt • $bestCount jumps ($burstRpm RPM)")
    }

    private fun formatShortTime(ms: Long): String {
        val sec = (ms / 1000L).coerceAtLeast(0L)
        return String.format(Locale.US, "%d:%02d", sec / 60L, sec % 60L)
    }

    private fun yuv420ToNv21(
        image: Image,
        out: ByteArray,
        outW: Int = (image.width and 1.inv()).coerceAtLeast(2),
        outH: Int = (image.height and 1.inv()).coerceAtLeast(2)
    ) {
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val crop = image.cropRect
        copyYuv420PlanesToNv21(
            srcWidth = image.width,
            srcHeight = image.height,
            outW = outW,
            outH = outH,
            yBuf = yPlane.buffer,
            yRowStride = yPlane.rowStride,
            yPixelStride = yPlane.pixelStride,
            uBuf = uPlane.buffer,
            uRowStride = uPlane.rowStride,
            uPixelStride = uPlane.pixelStride,
            vBuf = vPlane.buffer,
            vRowStride = vPlane.rowStride,
            vPixelStride = vPlane.pixelStride,
            out = out,
            cropLeft = crop?.left ?: 0,
            cropTop = crop?.top ?: 0
        )
    }

    /**
     * Zero-GC 2x/4x strided YUV_420_888 -> NV21 downsampler using bulk row ByteBuffer copies.
     * Eliminates 75% (1080p) to 94% (4K) of per-frame ML Kit RGBA conversion & GC churn with 0% accuracy loss.
     */
    private fun yuv420ToNv21Downsampled(
        image: Image,
        out: ByteArray,
        step: Int,
        outW: Int,
        outH: Int,
        yRowBuf: ByteArray,
        uRowBuf: ByteArray,
        vRowBuf: ByteArray
    ) {
        val width = image.width
        val height = image.height
        val crop = image.cropRect
        val safeCropLeft = ((crop?.left ?: 0).coerceIn(0, (width - 2).coerceAtLeast(0)) and 1.inv())
        val safeCropTop = ((crop?.top ?: 0).coerceIn(0, (height - 2).coerceAtLeast(0)) and 1.inv())
        val availWidth = (width - safeCropLeft).coerceAtLeast(2)
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer

        val yRowStride = yPlane.rowStride
        val yPixelStride = yPlane.pixelStride
        val yLimit = yBuf.limit()
        var pos = 0

        for (dy in 0 until outH) {
            val srcRow = (safeCropTop + dy * step).coerceAtMost((height - 1).coerceAtLeast(0))
            val rowStart = srcRow * yRowStride + safeCropLeft * yPixelStride
            if (yPixelStride == 1 && rowStart >= 0 && rowStart + availWidth <= yLimit && availWidth <= yRowBuf.size) {
                yBuf.position(rowStart)
                yBuf.get(yRowBuf, 0, availWidth)
                var sx = 0
                for (dx in 0 until outW) {
                    out[pos++] = if (sx < availWidth) yRowBuf[sx] else 0
                    sx += step
                }
            } else {
                var sx = 0
                for (dx in 0 until outW) {
                    val idx = rowStart + sx * yPixelStride
                    out[pos++] = if (idx in 0 until yLimit) yBuf.get(idx) else 0
                    sx += step
                }
            }
        }

        val outChromaH = outH / 2
        val outChromaW = outW / 2
        val uRowStride = uPlane.rowStride
        val uPixelStride = uPlane.pixelStride
        val vRowStride = vPlane.rowStride
        val vPixelStride = vPlane.pixelStride
        val uLimit = uBuf.limit()
        val vLimit = vBuf.limit()
        val chromaCropLeft = safeCropLeft / 2
        val chromaCropTop = safeCropTop / 2
        val srcChromaW = (availWidth / 2).coerceAtLeast(1)
        val srcChromaH = ((height / 2) - 1).coerceAtLeast(0)
        val uRowBytes = ((srcChromaW - 1) * uPixelStride + 1).coerceAtLeast(1)
        val vRowBytes = ((srcChromaW - 1) * vPixelStride + 1).coerceAtLeast(1)

        for (dy in 0 until outChromaH) {
            val srcChromaRow = (chromaCropTop + dy * step).coerceAtMost(srcChromaH)
            val uRowStart = srcChromaRow * uRowStride + chromaCropLeft * uPixelStride
            val vRowStart = srcChromaRow * vRowStride + chromaCropLeft * vPixelStride
            val canBulk = uRowStart >= 0 && vRowStart >= 0 &&
                uRowStart + uRowBytes <= uLimit &&
                vRowStart + vRowBytes <= vLimit &&
                uRowBytes <= uRowBuf.size &&
                vRowBytes <= vRowBuf.size
            if (canBulk) {
                uBuf.position(uRowStart)
                uBuf.get(uRowBuf, 0, uRowBytes)
                vBuf.position(vRowStart)
                vBuf.get(vRowBuf, 0, vRowBytes)
                var sx = 0
                for (dx in 0 until outChromaW) {
                    val vOff = sx * vPixelStride
                    val uOff = sx * uPixelStride
                    out[pos++] = if (vOff in 0 until vRowBytes) vRowBuf[vOff] else 128.toByte()
                    out[pos++] = if (uOff in 0 until uRowBytes) uRowBuf[uOff] else 128.toByte()
                    sx += step
                }
            } else {
                var sx = 0
                for (dx in 0 until outChromaW) {
                    val vIdx = vRowStart + sx * vPixelStride
                    val uIdx = uRowStart + sx * uPixelStride
                    out[pos++] = if (vIdx in 0 until vLimit) vBuf.get(vIdx) else 128.toByte()
                    out[pos++] = if (uIdx in 0 until uLimit) uBuf.get(uIdx) else 128.toByte()
                    sx += step
                }
            }
        }
    }

    private fun nv21ToFastPreviewBitmap(
        nv21: ByteArray,
        width: Int,
        height: Int,
        rotationDegrees: Int,
        reuseArgb: IntArray?,
        reuseBitmap: Bitmap? = null,
        config: Bitmap.Config = Bitmap.Config.RGB_565
    ): Pair<Bitmap?, IntArray?> {
        if (width <= 0 || height <= 0) return null to reuseArgb
        val maxSide = maxOf(width, height)
        val step = (maxSide / 420).coerceAtLeast(1)
        val dw = (width / step).coerceAtLeast(1)
        val dh = (height / step).coerceAtLeast(1)

        val isRotated90or270 = rotationDegrees == 90 || rotationDegrees == 270
        val outW = if (isRotated90or270) dh else dw
        val outH = if (isRotated90or270) dw else dh
        val totalPixels = outW * outH

        val argb = if (reuseArgb != null && reuseArgb.size >= totalPixels) {
            reuseArgb
        } else {
            IntArray(totalPixels)
        }

        val ySize = width * height
        val rot = ((rotationDegrees % 360) + 360) % 360

        for (y in 0 until dh) {
            val sy = y * step
            val yRowOffset = sy * width
            val uvRowOffset = ySize + (sy shr 1) * width
            for (x in 0 until dw) {
                val sx = x * step
                val yVal = (nv21[yRowOffset + sx].toInt() and 0xFF) - 16
                val uvIdx = uvRowOffset + (sx and 1.inv())
                val v = (nv21[uvIdx].toInt() and 0xFF) - 128
                val u = (nv21[uvIdx + 1].toInt() and 0xFF) - 128

                val y1192 = if (yVal > 0) 1192 * yVal else 0
                var r = (y1192 + 1634 * v) shr 10
                var g = (y1192 - 833 * v - 400 * u) shr 10
                var b = (y1192 + 2066 * u) shr 10
                if (r < 0) r = 0 else if (r > 255) r = 255
                if (g < 0) g = 0 else if (g > 255) g = 255
                if (b < 0) b = 0 else if (b > 255) b = 255

                val dstIdx = when (rot) {
                    90 -> x * outW + (dh - 1 - y)
                    180 -> (dh - 1 - y) * outW + (dw - 1 - x)
                    270 -> (dw - 1 - x) * outW + y
                    else -> y * outW + x
                }
                argb[dstIdx] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        val bmp = runCatching {
            val target = if (reuseBitmap != null && !reuseBitmap.isRecycled &&
                reuseBitmap.isMutable && reuseBitmap.config == config &&
                reuseBitmap.width == outW && reuseBitmap.height == outH
            ) {
                reuseBitmap
            } else {
                Bitmap.createBitmap(outW, outH, config)
            }
            target.setPixels(argb, 0, outW, 0, 0, outW, outH)
            target
        }.getOrNull()
        return bmp to argb
    }

    /**
     * Downsample step keeping short edge >= 540px for Referee 2 Eyes wrist crops
     * (at most 100 active crop frames per video), jumping wrist crop resolution 1.5x-2x on
     * 720p/1080p clips and preserving full `cEyes` authority (`[0.65, 1.00]`).
     */
    private fun computeRef2EyeDownsampleStep(imgW: Int, imgH: Int): Int {
        val minSide = minOf(imgW, imgH)
        return maxOf(1, minSide / 540)
    }

    /**
     * Sequential cache-friendly NV21 -> unrotated `ARGB_8888` conversion (zero scatter rotation!).
     * Upright rotation is applied inside `RtmPoseOnnxProvider` during direct ARGB preparation.
     */
    private fun nv21ToUnrotatedArgbBitmap(
        nv21: ByteArray,
        width: Int,
        height: Int,
        argbBuf: IntArray,
        reuseBitmap: Bitmap?
    ): Bitmap? {
        if (width <= 0 || height <= 0) return null
        val totalPixels = width * height
        if (nv21.size < totalPixels * 3 / 2 || argbBuf.size < totalPixels) return null

        var dstIdx = 0
        for (y in 0 until height) {
            val yRowOffset = y * width
            val uvRowOffset = totalPixels + (y shr 1) * width
            for (x in 0 until width) {
                val yVal = (nv21[yRowOffset + x].toInt() and 0xFF) - 16
                val uvIdx = uvRowOffset + (x and 1.inv())
                val v = (nv21[uvIdx].toInt() and 0xFF) - 128
                val u = (nv21[uvIdx + 1].toInt() and 0xFF) - 128

                val y1192 = if (yVal > 0) 1192 * yVal else 0
                var r = (y1192 + 1634 * v) shr 10
                var g = (y1192 - 833 * v - 400 * u) shr 10
                var b = (y1192 + 2066 * u) shr 10
                if (r < 0) r = 0 else if (r > 255) r = 255
                if (g < 0) g = 0 else if (g > 255) g = 255
                if (b < 0) b = 0 else if (b > 255) b = 255

                argbBuf[dstIdx++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        return runCatching {
            val target = if (reuseBitmap != null && !reuseBitmap.isRecycled &&
                reuseBitmap.isMutable && reuseBitmap.config == Bitmap.Config.ARGB_8888 &&
                reuseBitmap.width == width && reuseBitmap.height == height
            ) {
                reuseBitmap
            } else {
                Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            }
            target.setPixels(argbBuf, 0, width, 0, 0, width, height)
            target
        }.getOrNull()
    }

    /**
     * Copies & rotates an unrotated Heavy VAR `poseBmp` into a dedicated UI preview `RGB_565` bitmap
     * on the 160 ms UI cadence so Compose never reads a recycled producer slot.
     */
    private fun copyRotatedPreviewBitmap(
        srcBmp: Bitmap,
        rotationDegrees: Int,
        reusePreviewBmp: Bitmap?
    ): Bitmap? {
        if (srcBmp.isRecycled) return null
        val rot = ((rotationDegrees % 360) + 360) % 360
        val outW = if (rot == 90 || rot == 270) srcBmp.height else srcBmp.width
        val outH = if (rot == 90 || rot == 270) srcBmp.width else srcBmp.height
        return runCatching {
            val target = if (reusePreviewBmp != null && !reusePreviewBmp.isRecycled &&
                reusePreviewBmp.isMutable && reusePreviewBmp.config == Bitmap.Config.RGB_565 &&
                reusePreviewBmp.width == outW && reusePreviewBmp.height == outH
            ) {
                reusePreviewBmp
            } else {
                Bitmap.createBitmap(outW, outH, Bitmap.Config.RGB_565)
            }
            val canvas = Canvas(target)
            val m = Matrix()
            when (rot) {
                90 -> {
                    m.postRotate(90f)
                    m.postTranslate(outW.toFloat(), 0f)
                }
                180 -> {
                    m.postRotate(180f)
                    m.postTranslate(outW.toFloat(), outH.toFloat())
                }
                270 -> {
                    m.postRotate(270f)
                    m.postTranslate(0f, outH.toFloat())
                }
            }
            canvas.drawBitmap(srcBmp, m, null)
            target
        }.getOrNull()
    }

    /**
     * O(1)-RAM Streaming Audio Decoder -> Anti-Aliased 100 Hz STFT Flux.
     * Supports both `ENCODING_PCM_16BIT` and `ENCODING_PCM_FLOAT` decoders without allocating full-audio arrays!
     */
    private suspend fun decodeVideoAudioStreamingToFlux(
        uri: Uri,
        highRes200Hz: Boolean = false,
        onMonoChunk: ((FloatArray, Int, Int) -> Unit)? = null
    ): List<FluxSample> {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        return try {
            extractor.setDataSource(context, uri, null)
            var audioTrackIndex = -1
            var audioFormat: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("audio/")) {
                    audioTrackIndex = i
                    audioFormat = fmt
                    break
                }
            }
            if (audioTrackIndex < 0 || audioFormat == null) return emptyList()

            extractor.selectTrack(audioTrackIndex)
            val mime = audioFormat.getString(MediaFormat.KEY_MIME) ?: return emptyList()
            var sampleRate = audioFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            var channels = audioFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
            var pcmEncoding = if (audioFormat.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                audioFormat.getInteger(MediaFormat.KEY_PCM_ENCODING)
            } else {
                AudioFormat.ENCODING_PCM_16BIT
            }

            val activeCodec = MediaCodec.createDecoderByType(mime)
            codec = activeCodec
            activeCodec.configure(audioFormat, null, null, 0)
            activeCodec.start()

            val stftEngine = StftAudioEngine()
            var firstAudioPtsMs: Long? = null
            var streamSession: StftAudioEngine.StreamingOfflineSession? = null
            val accumulatedFlux = ArrayList<FluxSample>()
            var monoChunk = FloatArray(8192)
            val bufferInfo = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            var consecutiveTryAgain = 0
            var totalMonoFrames = 0L
            var maxFramesCap = sampleRate.toLong() * 7200L // up to 2 hours safety cap

            while (!outputDone && totalMonoFrames < maxFramesCap && currentCoroutineContext().isActive && !Thread.currentThread().isInterrupted) {
                if (!inputDone) {
                    val inIdx = activeCodec.dequeueInputBuffer(5_000L)
                    if (inIdx >= 0) {
                        consecutiveTryAgain = 0
                        val inBuf = activeCodec.getInputBuffer(inIdx)
                        val readSize = if (inBuf != null) extractor.readSampleData(inBuf, 0) else -1
                        if (readSize < 0) {
                            activeCodec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            activeCodec.queueInputBuffer(inIdx, 0, readSize, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIdx = activeCodec.dequeueOutputBuffer(bufferInfo, 5_000L)
                if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    consecutiveTryAgain = 0
                    val newFmt = activeCodec.outputFormat
                    if (newFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                        val newSr = newFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                        if (newSr > 0 && newSr != sampleRate) {
                            // [P2-06] Handle HE-AAC SBR post-priming sample-rate updates (e.g. 24 kHz -> 48 kHz)
                            streamSession?.let { active ->
                                accumulatedFlux.addAll(active.finish())
                            }
                            sampleRate = newSr
                            maxFramesCap = sampleRate.toLong() * 7200L
                            // Reset to null so the first post-format-change buffer supplies its real PTS.
                            firstAudioPtsMs = null
                            streamSession = null
                        }
                    }
                    if (newFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                        channels = newFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceAtLeast(1)
                    }
                    if (newFmt.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                        pcmEncoding = newFmt.getInteger(MediaFormat.KEY_PCM_ENCODING)
                    }
                } else if (outIdx >= 0) {
                    consecutiveTryAgain = 0
                    val outBuf = activeCodec.getOutputBuffer(outIdx)
                    if (outBuf != null && bufferInfo.size > 0) {
                        val ptsMs = (bufferInfo.presentationTimeUs / 1000L).coerceAtLeast(0L)
                        if (firstAudioPtsMs == null) {
                            firstAudioPtsMs = ptsMs
                        }
                        val activeStream = streamSession ?: stftEngine.StreamingOfflineSession(
                            sampleRate, highRes200Hz = highRes200Hz, startOffsetMs = firstAudioPtsMs ?: 0L
                        ).also { streamSession = it }
                        outBuf.position(bufferInfo.offset)
                        outBuf.limit(bufferInfo.offset + bufferInfo.size)
                        if (pcmEncoding == AudioFormat.ENCODING_PCM_FLOAT) {
                            val floats = outBuf.order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
                            val count = floats.remaining()
                            val framesInBuf = count / channels
                            if (monoChunk.size < framesInBuf) monoChunk = FloatArray(framesInBuf * 2)
                            var mLen = 0
                            var i = 0
                            while (i + channels <= count) {
                                var sum = 0f
                                for (ch in 0 until channels) {
                                    val rawSample = floats.get(i + ch)
                                    sum += if (rawSample.isFinite()) rawSample.coerceIn(-1f, 1f) else 0f
                                }
                                monoChunk[mLen++] = sum / channels
                                i += channels
                            }
                            activeStream.feedMonoChunk(monoChunk, mLen)
                            onMonoChunk?.invoke(monoChunk, mLen, sampleRate)
                            totalMonoFrames += mLen
                        } else {
                            val shorts = outBuf.order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                            val count = shorts.remaining()
                            val framesInBuf = count / channels
                            if (monoChunk.size < framesInBuf) monoChunk = FloatArray(framesInBuf * 2)
                            var mLen = 0
                            var i = 0
                            while (i + channels <= count) {
                                var sum = 0f
                                for (ch in 0 until channels) {
                                    sum += shorts.get(i + ch) * (1f / 32768f)
                                }
                                monoChunk[mLen++] = sum / channels
                                i += channels
                            }
                            activeStream.feedMonoChunk(monoChunk, mLen)
                            onMonoChunk?.invoke(monoChunk, mLen, sampleRate)
                            totalMonoFrames += mLen
                        }
                    }
                    activeCodec.releaseOutputBuffer(outIdx, false)
                    if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                        outputDone = true
                    }
                } else if (outIdx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                    consecutiveTryAgain++
                    if ((inputDone && consecutiveTryAgain >= 400) || consecutiveTryAgain >= 1000) {
                        outputDone = true
                    }
                }
            }

            if (!currentCoroutineContext().isActive || totalMonoFrames < 1024L) {
                emptyList()
            } else {
                val tail = streamSession?.finish() ?: emptyList()
                if (accumulatedFlux.isEmpty()) tail else {
                    accumulatedFlux.addAll(tail)
                    accumulatedFlux
                }
            }
        } catch (ce: kotlinx.coroutines.CancellationException) {
            throw ce
        } catch (e: Exception) {
            DevBlackBox.logError("AUDIO", "video_audio_extract", e)
            emptyList()
        } finally {
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            runCatching { extractor.release() }
        }
    }

    private fun findNearestFeatureIndex(features: List<FeatureFrame>, tsMs: Long): Int {
        if (features.isEmpty()) return 0
        var lo = 0
        var hi = features.lastIndex
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (features[mid].timestampMs < tsMs) lo = mid + 1 else hi = mid
        }
        val clamped = lo.coerceIn(0, features.lastIndex)
        if (clamped > 0 && abs(features[clamped - 1].timestampMs - tsMs) < abs(features[clamped].timestampMs - tsMs)) {
            return clamped - 1
        }
        return clamped
    }

    private fun lowerBoundFluxIndex(flux: List<FluxSample>, n: Int, targetMs: Long): Int {
        if (n <= 0) return 0
        var lo = 0
        var hi = n
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (flux[mid].timestampMs < targetMs) lo = mid + 1 else hi = mid
        }
        return lo
    }

    /**
     * [AI-19] Wires Studio ONNX factorized trick logits (`ropeMultLogits`, `armLogits`, `legLogits`)
     * cleanly into telemetry events while preserving Pass-1 kinematic detections when ONNX logits are neutral.
     */
    private fun resolveStudioOnnxMove(
        temporal: TemporalOutput,
        fallbackMove: KineticMove,
        cycleDtMs: Long = -1L,
        flightMs: Long = -1L
    ): KineticMove = Companion.resolveStudioOnnxMove(temporal, fallbackMove, cycleDtMs, flightMs)

    private fun sampleFluxMaxInWindow(flux: List<FluxSample>, tsMs: Long, halfWinMs: Long): Float {
        if (flux.isEmpty()) return 0f
        val loTs = tsMs - halfWinMs
        val hiTs = tsMs + halfWinMs
        var lo = 0
        var hi = flux.lastIndex
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (flux[mid].timestampMs < loTs) lo = mid + 1 else hi = mid
        }
        var best = 0f
        var idx = lo
        while (idx < flux.size && flux[idx].timestampMs <= hiTs) {
            val s = flux[idx]
            val v = maxOf(s.coincidentJumpEnergy, maxOf(s.wideHigh, s.high1))
            if (v.isFinite() && v > best) best = v
            idx++
        }
        return best
    }

    companion object {
        /**
         * [SSOT-02] Strictly causal 2.5s (500-frame at 200 Hz) trailing local adaptive MAD Z-score
         * matching Cloud `extract_poses.py:compute_audio_200hz_features(causal=True)` bit-for-bit:
         * `a = max(0, i - 499)`, `b = i + 1`, `step = max(1, (b - a) / 64)`, `med + 1e-5`, `mad + 1e-4`, `clip(-2, 6)`.
         */
        internal fun computeSeriesMadZ(series: FloatArray): FloatArray {
            val n = series.size
            if (n == 0) return FloatArray(0)
            val out = FloatArray(n)
            // For any window length L in 1..500 with step = max(1, L / 64), sample count <= 127.
            val scratch = FloatArray(128)
            val winLen = 500
            for (i in 0 until n) {
                val a = max(0, i - winLen + 1)
                val b = i + 1
                val span = b - a
                val step = max(1, span / 64)
                var sc = 0
                var k = a
                while (k < b && sc < scratch.size) {
                    val sv = series[k]
                    scratch[sc++] = if (sv.isFinite()) sv else 0f
                    k += step
                }
                val med = if (sc > 0) {
                    scratch.sort(0, sc)
                    val mid = sc / 2
                    val rawMed = if ((sc and 1) == 0) {
                        0.5f * (scratch[mid - 1] + scratch[mid])
                    } else {
                        scratch[mid]
                    }
                    rawMed + 1e-5f
                } else {
                    1e-5f
                }
                for (m in 0 until sc) {
                    scratch[m] = abs(scratch[m] - med)
                }
                val mad = if (sc > 0) {
                    scratch.sort(0, sc)
                    val mid = sc / 2
                    val rawMad = if ((sc and 1) == 0) {
                        0.5f * (scratch[mid - 1] + scratch[mid])
                    } else {
                        scratch[mid]
                    }
                    rawMad + 1e-4f
                } else {
                    1e-4f
                }
                val cur = series[i]
                val v = if (cur.isFinite()) cur else 0f
                out[i] = ((v - med) / mad).coerceIn(-2f, 6f)
            }
            return out
        }

        private val ALL_MOVES = KineticMove.entries.toTypedArray()
        private const val TURBO_WORKER_WARMUP_MS = 600L
        private const val STUDIO_IDLE_POST_ROLL_COOLDOWN_MS = 2000L
        private const val STUDIO_IDLE_VISUAL_WAKE_AUDIO = 4.5f
        private const val STUDIO_IDLE_VISUAL_WAKE_MUTED = 3.5f
        /**
         * [AI-19] Physics-guarded Studio ONNX trick resolution:
         * - Blocks physically impossible TRIPLE_UNDER (< 580 ms inter-jump cycle) and
         *   DOUBLE_UNDER (< 490 ms inter-jump cycle) on rapid basic-jump cadences (125-140 RPM),
         *   including impossible Pass-1 fallback labels.
         */
        internal fun resolveStudioOnnxMove(
            temporal: TemporalOutput,
            fallbackMove: KineticMove,
            cycleDtMs: Long = -1L,
            flightMs: Long = -1L
        ): KineticMove {
            // [T3-02] Evidence-based DU/TU acceptance: when measured airborne flight duration
            // proves elite fast DU (>= 300 ms, cycle >= 380 ms) or TU (>= 460 ms, cycle >= 500 ms),
            // lift the conservative 490/580 ms cadence floor without relaxing unverified fast SU.
            val effectiveCycleDtMs = when {
                flightMs >= 460L && cycleDtMs in 500L..579L -> 580L
                flightMs >= 300L && cycleDtMs in 380L..489L -> 490L
                else -> cycleDtMs
            }
            val ord = com.jumpropeai.nativebridge.JumpvexNativeBridge.resolveStudioOnnxMove(
                fallbackMoveOrdinal = fallbackMove.ordinal,
                cycleDtMs = effectiveCycleDtMs,
                isDegradedFallback = temporal.isDegradedFallback,
                ropeMultLogits = temporal.ropeMultLogits,
                armLogits = temporal.armLogits,
                legLogits = temporal.legLogits
            )
            return ALL_MOVES[ord.coerceIn(0, ALL_MOVES.size - 1)]
        }

        internal fun copyYuv420PlanesToNv21(
            srcWidth: Int,
            srcHeight: Int,
            outW: Int,
            outH: Int,
            yBuf: ByteBuffer,
            yRowStride: Int,
            yPixelStride: Int,
            uBuf: ByteBuffer,
            uRowStride: Int,
            uPixelStride: Int,
            vBuf: ByteBuffer,
            vRowStride: Int,
            vPixelStride: Int,
            out: ByteArray,
            cropLeft: Int = 0,
            cropTop: Int = 0
        ) {
            val safeCropLeft = (cropLeft.coerceIn(0, (srcWidth - 2).coerceAtLeast(0)) and 1.inv())
            val safeCropTop = (cropTop.coerceIn(0, (srcHeight - 2).coerceAtLeast(0)) and 1.inv())
            val width = (outW.coerceIn(0, srcWidth) and 1.inv())
            val height = (outH.coerceIn(0, srcHeight) and 1.inv())
            if (width < 2 || height < 2) return
            val needed = width * height * 3 / 2
            if (out.size < needed) return

            val availW = (srcWidth - safeCropLeft).coerceAtLeast(0)
            val availH = (srcHeight - safeCropTop).coerceAtLeast(0)
            val copyW = minOf(width, availW)
            val yLimit = yBuf.limit()
            var pos = 0
            if (safeCropLeft == 0 && safeCropTop == 0 &&
                yPixelStride == 1 && yRowStride == width && width == srcWidth && yLimit >= width * height
            ) {
                yBuf.position(0)
                yBuf.get(out, 0, width * height)
                pos = width * height
            } else {
                for (row in 0 until height) {
                    if (row >= availH) {
                        java.util.Arrays.fill(out, pos, pos + width, 0.toByte())
                        pos += width
                        continue
                    }
                    val rowStart = (safeCropTop + row) * yRowStride + safeCropLeft * yPixelStride
                    if (yPixelStride == 1 && rowStart >= 0 && rowStart + copyW <= yLimit) {
                        yBuf.position(rowStart)
                        yBuf.get(out, pos, copyW)
                        if (copyW < width) {
                            java.util.Arrays.fill(out, pos + copyW, pos + width, 0.toByte())
                        }
                        pos += width
                    } else {
                        for (col in 0 until width) {
                            val idx = if (col < availW) rowStart + col * yPixelStride else -1
                            out[pos++] = if (idx in 0 until yLimit) yBuf.get(idx) else 0
                        }
                    }
                }
            }

            // [P0-06] Always use explicit V/U stride interleaving — never assume NV21 via vBuf.get(1) == uBuf.get(0),
            // which misclassifies MTK NV12 frames whenever U0 == U1 and causes a 2 px U-chroma shift.
            val chromaH = height / 2
            val chromaW = width / 2
            val chromaCropLeft = safeCropLeft / 2
            val chromaCropTop = safeCropTop / 2
            val availChromaW = availW / 2
            val availChromaH = availH / 2
            val vLimit = vBuf.limit()
            val uLimit = uBuf.limit()
            for (row in 0 until chromaH) {
                if (row >= availChromaH) {
                    java.util.Arrays.fill(out, pos, pos + chromaW * 2, 128.toByte())
                    pos += chromaW * 2
                    continue
                }
                val srcChromaRow = chromaCropTop + row
                val vRowStart = srcChromaRow * vRowStride + chromaCropLeft * vPixelStride
                val uRowStart = srcChromaRow * uRowStride + chromaCropLeft * uPixelStride
                for (col in 0 until chromaW) {
                    val vIdx = if (col < availChromaW) vRowStart + col * vPixelStride else -1
                    val uIdx = if (col < availChromaW) uRowStart + col * uPixelStride else -1
                    out[pos++] = if (vIdx in 0 until vLimit) vBuf.get(vIdx) else 128.toByte()
                    out[pos++] = if (uIdx in 0 until uLimit) uBuf.get(uIdx) else 128.toByte()
                }
            }
        }
    }
}

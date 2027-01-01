package com.jumpropeai.ui

import android.app.Application
import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.net.Uri
import android.os.SystemClock
import androidx.camera.core.CameraSelector
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.jumpropeai.BuildConfig
import com.jumpropeai.ai.AcousticFingerprint
import com.jumpropeai.ai.BattleArenaState
import com.jumpropeai.ai.BattleMode
import com.jumpropeai.ai.BodyLandmark
import com.jumpropeai.ai.FormCoachSnapshot
import com.jumpropeai.ai.FramingStatus
import com.jumpropeai.ai.FusionEngine
import com.jumpropeai.ai.GestureTrigger
import com.jumpropeai.ai.JumpDetector
import com.jumpropeai.ai.JumpStyle
import com.jumpropeai.ai.KineticMove
import com.jumpropeai.ai.KineticTrickCoach
import com.jumpropeai.ai.NeuralFramePrediction
import com.jumpropeai.ai.PlyometricAnalyzer
import com.jumpropeai.ai.PlyometricSnapshot
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.signal.KinematicSignalExtractor
import com.jumpropeai.ai.signal.PhysicalScaleCalibrator
import com.jumpropeai.ai.temporal.LiveTemporalLoader
import com.jumpropeai.ai.temporal.ModelCalibrationMeta
import com.jumpropeai.ai.temporal.TemporalCore
import com.jumpropeai.ai.temporal.TemporalOutput
import com.jumpropeai.ai.trick.TrickClassifier
import com.jumpropeai.ai.SplitBattleArenaEngine
import com.jumpropeai.ai.TouchlessGestureController
import com.jumpropeai.system.TrackingLostFeedbackController
import com.jumpropeai.ai.TripAutopsyResult
import com.jumpropeai.audio.AudioCue
import com.jumpropeai.audio.BeatSyncEngine
import com.jumpropeai.audio.BeatSyncSnapshot
import com.jumpropeai.audio.PacemakerMode
import com.jumpropeai.audio.PacemakerSynthesizer
import com.jumpropeai.audio.StftAudioEngine
import com.jumpropeai.data.CumulativeStats
import com.jumpropeai.data.WorkoutHistoryRepository
import com.jumpropeai.data.WorkoutSession
import com.jumpropeai.data.WorkoutSqliteStore
import com.jumpropeai.debug.ActiveLearningFixExporter
import com.jumpropeai.debug.CorrectionLabel
import com.jumpropeai.debug.PerfStats
import com.jumpropeai.debug.DevBlackBox
import com.jumpropeai.debug.SessionDiagnosticLogger
import com.jumpropeai.metrics.MetricsTracker
import com.jumpropeai.metrics.RopeType
import com.jumpropeai.metrics.WorkoutMetrics
import com.jumpropeai.sensors.HeartRateScanSnapshot
import com.jumpropeai.sensors.OpticalHeartRateScanner
import com.jumpropeai.sensors.PocketImuEngine
import com.jumpropeai.system.ThermalGovernor
import com.jumpropeai.system.ThermalTier
import com.jumpropeai.system.WorkoutForegroundService
import com.jumpropeai.update.AppReleaseInfo
import com.jumpropeai.update.AppUpdateChecker
import com.jumpropeai.data.SessionSource
import com.jumpropeai.ui.shared.SignatureGender
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.shared.StudioPoseRenderMode
import com.jumpropeai.update.UpdateCheckResult
import com.jumpropeai.video.StudioPrecisionTier
import com.jumpropeai.video.VideoAnalysisProgress
import com.jumpropeai.video.VideoAnalysisResult
import com.jumpropeai.video.VideoJumpAnalyzer
import com.jumpropeai.video.VideoStudioMode
import com.jumpropeai.workout.AdaptiveWeekPlan
import com.jumpropeai.workout.HiitPhase
import com.jumpropeai.workout.SkillAcademyEngine
import com.jumpropeai.workout.SkillNode
import com.jumpropeai.workout.WorkoutConfig
import com.jumpropeai.workout.WorkoutModeEvaluator
import com.jumpropeai.workout.WorkoutModeType
import com.jumpropeai.workout.WorkoutProgress
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.roundToInt

enum class SensorMode(val label: String, val isLabsOnly: Boolean = false) {
    FUSION("Fusion AI"),
    POCKET_IMU("Pocket IMU", isLabsOnly = true),
    AUDIO_ONLY("Audio Eco"),
    CAMERA_ONLY("Camera");

    companion object {
        /**
         * [UI-06] Core-First UX: Primary 1-tap sensor cycle excludes peripheral/Labs modes
         * (Pocket IMU) so Day-1 UX focuses on core camera/audio workout loops.
         */
        fun nextCoreMode(current: SensorMode): SensorMode = when (current) {
            FUSION -> AUDIO_ONLY
            AUDIO_ONLY -> CAMERA_ONLY
            CAMERA_ONLY -> FUSION
            POCKET_IMU -> FUSION
        }
    }
}

data class JumpRopeUiState(
    val isSessionRunning: Boolean = false,
    val lensFacing: Int = CameraSelector.LENS_FACING_FRONT,
    val sensorMode: SensorMode = SensorMode.FUSION,
    val hasAudioPermission: Boolean = false,
    val showSkeletonOverlay: Boolean = false,
    val isAudioEnabled: Boolean = true,
    val isEcoMode: Boolean = false,
    val autoHideControlsWhileActive: Boolean = false,
    val isControlsVisible: Boolean = true,
    val startCountdownDurationSec: Int = 3,
    val preStartCountdownRemaining: Int = 0,
    // Touchless Gesture, Double-Clap & Smart Framing (v4.0 – v6.1)
    val isGestureControlEnabled: Boolean = true,
    val isDoubleClapEnabled: Boolean = false,
    val framingStatus: FramingStatus = FramingStatus.NO_PERSON,
    val gestureHoldProgress: Float = 0f,
    // Athlete Profile & Rope Physics (v4.0)
    val userWeightKg: Int = 65,
    val ropeType: RopeType = RopeType.SPEED_CABLE,
    val dailyGoalJumps: Int = 500,
    // v4.2 - v8.2 Phone-Only Pro Suite (Zero Watch!)
    val pacemakerMode: PacemakerMode = PacemakerMode.OFF,
    val pacemakerRpm: Int = 0,
    val pacemakerBluetoothOffsetMs: Int = 0,
    val selectedSkeletonStyle: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME,
    val selectedSignatureGender: SignatureGender = SignatureGender.AUTO,
    val studioPoseRenderMode: StudioPoseRenderMode = StudioPoseRenderMode.VIDEO_AND_POSE,
    val plyometrics: PlyometricSnapshot = PlyometricSnapshot(),
    val tripAutopsy: TripAutopsyResult? = null,
    val heartRateSnapshot: HeartRateScanSnapshot = HeartRateScanSnapshot(),
    val showHeartRateDialog: Boolean = false,
    val showSkillAcademyDialog: Boolean = false,
    val skillNodes: List<SkillNode> = emptyList(),
    val adaptivePlan: List<AdaptiveWeekPlan> = emptyList(),
    val battleState: BattleArenaState = BattleArenaState(),
    val thermalTier: ThermalTier = ThermalTier.COOL,
    // Diagnostics & Performance
    val isDiagnosticsEnabled: Boolean = false,
    val perfStats: PerfStats = PerfStats(),
    // Live Metrics & AI Coaching
    val metrics: WorkoutMetrics = WorkoutMetrics(),
    val jumpStyle: JumpStyle = JumpStyle.REGULAR,
    val currentMove: KineticMove = KineticMove.REGULAR,
    val moveCounts: Map<KineticMove, Int> = emptyMap(),
    val comboCount: Int = 0,
    val formCoach: FormCoachSnapshot = FormCoachSnapshot(),
    val beatSync: BeatSyncSnapshot = BeatSyncSnapshot(),
    val fingerprint: AcousticFingerprint = AcousticFingerprint(),
    val tripsCount: Int = 0,
    val workoutConfig: WorkoutConfig = WorkoutConfig(),
    val workoutProgress: WorkoutProgress = WorkoutProgress(),
    val completedSessionSummary: WorkoutSession? = null,
    val historySessions: List<WorkoutSession> = emptyList(),
    val cumulativeStats: CumulativeStats = CumulativeStats(),
    val showModeSheet: Boolean = false,
    // Video Studio analysis state
    val showVideoSheet: Boolean = false,
    val videoStudioMode: VideoStudioMode = VideoStudioMode.AUTO_HYBRID,
    val studioPrecisionTier: StudioPrecisionTier = StudioPrecisionTier.HEAVY_VAR,
    val isVideoShuffleMode: Boolean = false,
    val isAnalyzingVideo: Boolean = false,
    val videoProgress: VideoAnalysisProgress? = null,
    val videoResult: VideoAnalysisResult? = null,
    val videoError: String? = null,
    val videoQueueIndex: Int = 0,
    val videoQueueTotal: Int = 0,
    val batchCompletedResults: List<VideoAnalysisResult> = emptyList(),
    // In-App Update state
    val availableUpdate: AppReleaseInfo? = null,
    val showUpdateDialog: Boolean = false,
    val isCheckingUpdate: Boolean = false,
    val updateStatusMessage: String? = null
) {
    val isCameraActive: Boolean
        get() = sensorMode != SensorMode.AUDIO_ONLY &&
            sensorMode != SensorMode.POCKET_IMU &&
            !showVideoSheet &&
            !showHeartRateDialog

    val hasActiveProgress: Boolean
        get() = metrics.jumpCount > 0 || metrics.elapsedMs >= 1000L

    val isCountingDown: Boolean
        get() = preStartCountdownRemaining > 0
}

class JumpRopeViewModel(application: Application) : AndroidViewModel(application) {

    private val prefs = application.getSharedPreferences("jumpvex_prefs", Context.MODE_PRIVATE)
    private val jumpDetector = JumpDetector()
    private val fusionEngine = FusionEngine()
    private val liveSignalExtractorV18 = KinematicSignalExtractor(useHalpe26 = true)
    private val liveCalibMeta: ModelCalibrationMeta = runCatching {
        application.applicationContext.assets.open("models/model_meta.json").use {
            ModelCalibrationMeta.fromStream(it)
        }
    }.getOrDefault(ModelCalibrationMeta()).also { meta ->
        fusionEngine.updateCalibrationMeta(meta.threshold, meta.activeWeight)
        DevBlackBox.log(
            pipe = "CONFIG",
            event = "model_meta_loaded",
            details = mapOf(
                "version" to meta.modelVersion,
                "schemaSha" to (meta.channelSchemaSha256?.take(12) ?: "none"),
                "numChannels" to FeatureFrame.NUM_CHANNELS,
                "threshold" to meta.threshold,
                "activeWeight" to meta.activeWeight,
                "minRefractoryMs" to meta.minRefractoryMs,
                "minKinLift" to meta.minKinematicLift,
                "minHipLift" to meta.minHipLift,
                "minDistalConf" to meta.minDistalConf,
                "minWristAct" to meta.minWristActivity,
                "shuffleVetoScore" to meta.shuffleVetoScoreThreshold,
                "shuffleVetoRatio" to meta.shuffleVetoMinRatio,
                "studioGateThr" to meta.studioGlobalGateThreshold,
                "miniVarEnabled" to meta.miniVarEnabled,
                "mvRopelessThr" to meta.miniVarRopelessVetoThreshold,
                "mvMinEyeScale" to meta.miniVarMinEyeScaleConfidence,
                "mvMaxEarsVeto" to meta.miniVarMaxEarsForVeto,
                "mvStrongEyesThr" to meta.miniVarStrongEyesOverrideThreshold,
                "mvStrongEyesScale" to meta.miniVarStrongEyesOverrideMinScale
            ),
            urgentFlush = true
        )
    }
    private val liveTemporalCore: TemporalCore = LiveTemporalLoader.loadBestLiveCore(
        openAsset = { path -> runCatching { application.applicationContext.assets.open(path) }.getOrNull() },
        failLoudOnError = false
    ).also { core ->
        DevBlackBox.log(
            pipe = "JNI",
            event = "runtime_engines_init",
            details = mapOf(
                "rustJniAvailable" to KinematicSignalExtractor.isNativeCoreAvailable(),
                "liveModelId" to core.loadStatus.modelId,
                "liveLoaded" to core.loadStatus.loaded,
                "liveLoadMs" to core.loadStatus.loadMs,
                "liveSchemaSha" to core.loadStatus.schemaHashHex.take(12),
                "liveErr" to (core.loadStatus.errorReason ?: "none")
            ),
            urgentFlush = true
        )
    }
    private val liveGridFeature = FeatureFrame(
        timestampMs = 0L,
        channels = FloatArray(FeatureFrame.NUM_CHANNELS),
        torsoScalePx = 120f,
        legScalePx = 140f,
        meanDistalConf = 0f,
        hasWorld3D = false,
        isFrontFacing = true
    )
    private val liveAudioWindowScratch = FloatArray(2)
    private val liveScaleCalibrator = PhysicalScaleCalibrator()
    private val sensorManager = application.applicationContext.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private var gravityListenerRegistered = false
    private var lastLiveCandidateRejectedLogMs = 0L
    private var lastAudioCaptureLogged: Boolean? = null
    private val gravitySensorListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            if (event.values.size >= 3) {
                liveScaleCalibrator.updateGravity(event.values[0], event.values[1], event.values[2])
            }
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
    }

    private val liveStateLock = Any()
    private val sessionEpoch = AtomicLong(0L)
    private val isCleared = AtomicBoolean(false)
    private val videoRunToken = AtomicLong(0L)
    private val videoMutex = Mutex()
    private val historyMutex = Mutex()
    private val isExportingBackup = AtomicBoolean(false)
    private val isExportingDiagnostic = AtomicBoolean(false)

    private val liveTrickClassifierV18 = TrickClassifier()
    private val liveV18MoveCounts = LinkedHashMap<KineticMove, Int>()
    private var liveV18PrevNonRegularMove: KineticMove? = null
    private var liveV18ComboCount: Int = 0
    @Volatile private var latestLiveNeuralPred: NeuralFramePrediction = NeuralFramePrediction()
    @Volatile private var latestLiveTemporalV18: TemporalOutput? = null
    @Volatile private var latestOpticalKneeAnkleEnergy: Float = 0f
    @Volatile private var latestOpticalSubFootRopeEnergy: Float = 0f
    private val recentVisualPassMs = LongArray(8)
    private var recentVisualPassHead = 0
    private var recentVisualPassCount = 0
    private var prevVisualSubFootHigh = false

    fun updateLiveOpticalRopeEnergy(kneeAnkleEnergy: Float, subFootRopeEnergy: Float) {
        latestOpticalKneeAnkleEnergy = if (kneeAnkleEnergy.isFinite()) kneeAnkleEnergy.coerceAtLeast(0f) else 0f
        val cleanSubFoot = if (subFootRopeEnergy.isFinite()) subFootRopeEnergy.coerceAtLeast(0f) else 0f
        latestOpticalSubFootRopeEnergy = cleanSubFoot
        val isHigh = cleanSubFoot >= 0.60f
        synchronized(liveStateLock) {
            if (isHigh && !prevVisualSubFootHigh) {
                recentVisualPassMs[recentVisualPassHead] = SystemClock.elapsedRealtime()
                recentVisualPassHead = (recentVisualPassHead + 1) % recentVisualPassMs.size
                if (recentVisualPassCount < recentVisualPassMs.size) recentVisualPassCount++
            }
            prevVisualSubFootHigh = isHigh
        }
    }

    private fun registerGravityCalibrator() {
        if (gravityListenerRegistered) return
        val sm = sensorManager ?: return
        val gravity = sm.getDefaultSensor(Sensor.TYPE_GRAVITY) ?: return
        gravityListenerRegistered = sm.registerListener(gravitySensorListener, gravity, SensorManager.SENSOR_DELAY_UI)
    }

    private fun unregisterGravityCalibrator() {
        if (!gravityListenerRegistered) return
        sensorManager?.unregisterListener(gravitySensorListener)
        gravityListenerRegistered = false
    }

    private fun countRecentVisualPassesInFlight(peakMs: Long, halfWinMs: Long): Int {
        synchronized(liveStateLock) {
            var count = 0
            for (i in 0 until recentVisualPassCount) {
                if (kotlin.math.abs(recentVisualPassMs[i] - peakMs) <= halfWinMs) count++
            }
            return count
        }
    }

    private fun countRecentAudioBurstsInFlight(audioHistory: List<com.jumpropeai.audio.FluxSample>, peakMs: Long, halfWinMs: Long): Int {
        if (audioHistory.isEmpty()) return 0
        val loMs = peakMs - halfWinMs
        val hiMs = peakMs + halfWinMs
        var bursts = 0
        var prevHigh = false
        for (i in audioHistory.indices) {
            val s = audioHistory[i]
            if (s.timestampMs < loMs) continue
            if (s.timestampMs > hiMs) break
            val high = s.wideHigh >= 3.5f || s.coincidentJumpEnergy >= 0.6f
            if (high && !prevHigh) bursts++
            prevHigh = high
        }
        return bursts
    }

    private fun findAudioLandingTimestampMs(
        audioHistory: List<com.jumpropeai.audio.FluxSample>,
        refMs: Long,
        halfWinMs: Long = 35L
    ): Long {
        if (audioHistory.isEmpty()) return -1L
        val loMs = refMs - halfWinMs
        val hiMs = refMs + halfWinMs
        var bestTs = -1L
        var bestScore = 1.2f
        for (i in audioHistory.indices) {
            val s = audioHistory[i]
            if (s.timestampMs < loMs) continue
            if (s.timestampMs > hiMs) break
            val score = s.bass + 0.5f * s.mid + s.coincidentJumpEnergy
            if (score.isFinite() && score > bestScore) {
                bestScore = score
                bestTs = s.timestampMs
            }
        }
        return bestTs
    }

    private fun isComboMilestone(comboCount: Int): Boolean {
        return comboCount == 10 ||
            comboCount == 25 ||
            comboCount == 50 ||
            (comboCount >= 100 && comboCount % 50 == 0)
    }

    private val kineticTrickCoach = KineticTrickCoach()
    private val touchlessController = TouchlessGestureController()
    private val trackingLostController = TrackingLostFeedbackController()
    private val beatSyncEngine = BeatSyncEngine()
    private val stftAudioEngine = StftAudioEngine()
    private val metricsTracker = MetricsTracker()
    private val diagnosticLogger = SessionDiagnosticLogger()
    private val videoAnalyzer = VideoJumpAnalyzer(application.applicationContext)
    private val plyometricAnalyzer = PlyometricAnalyzer()
    private val pocketImuEngine = PocketImuEngine()
    private val opticalHrScanner = OpticalHeartRateScanner()
    private val splitBattleArena = SplitBattleArenaEngine()
    private val thermalGovernor = ThermalGovernor(application.applicationContext)
    private val pacemakerSynthesizer = PacemakerSynthesizer(
        onTickPlayed = { durationMs -> notifySpeakerPlayed(durationMs) }
    )
    private val pocketImuHost = PocketImuEngine.AndroidSensorHost(
        context = application.applicationContext,
        engine = pocketImuEngine,
        onJump = { ev -> onPocketImuJumpFromSensor(ev.timestampMs, ev.isDoubleUnder) }
    )
    private val sqliteStore = WorkoutSqliteStore(application.applicationContext)
    private val historyDbExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "JumpvexHistoryDb").apply { isDaemon = true }
    }
    private val historyDbDispatcher = historyDbExecutor.asCoroutineDispatcher()
    private val historyRepository = WorkoutHistoryRepository(
        storageFile = File(application.filesDir, "workout_history.json"),
        sqliteStore = sqliteStore
    )

    private val initialWeightKg = prefs.getInt(KEY_USER_WEIGHT_KG, 65).coerceIn(30, 200)
    private val initialRopeType = runCatching {
        RopeType.valueOf(prefs.getString(KEY_ROPE_TYPE, RopeType.SPEED_CABLE.name) ?: RopeType.SPEED_CABLE.name)
    }.getOrDefault(RopeType.SPEED_CABLE)

    private val initialPacemakerBtOffsetMs = PacemakerSynthesizer.clampBluetoothOffsetMs(
        prefs.getInt(KEY_PACEMAKER_BT_OFFSET_MS, 0)
    )

    private val _uiState = MutableStateFlow(
        JumpRopeUiState(
            startCountdownDurationSec = prefs.getInt(KEY_START_COUNTDOWN_SEC, 3),
            autoHideControlsWhileActive = prefs.getBoolean(KEY_AUTO_HIDE_CONTROLS, false),
            isDiagnosticsEnabled = prefs.getBoolean(KEY_DIAGNOSTICS_ENABLED, false),
            isGestureControlEnabled = prefs.getBoolean(KEY_GESTURE_ENABLED, true),
            userWeightKg = initialWeightKg,
            ropeType = initialRopeType,
            dailyGoalJumps = prefs.getInt(KEY_DAILY_GOAL_JUMPS, 500).coerceIn(50, 20_000),
            pacemakerBluetoothOffsetMs = initialPacemakerBtOffsetMs
        )
    )
    val uiState: StateFlow<JumpRopeUiState> = _uiState.asStateFlow()

    // Isolated high-frequency pose stream so ONLY PoseOverlay redraws at 18-30 FPS
    private val _latestPose = MutableStateFlow<PoseFrame?>(null)
    val latestPose: StateFlow<PoseFrame?> = _latestPose.asStateFlow()

    private val _audioCues = MutableSharedFlow<AudioCue>(extraBufferCapacity = 16)
    val audioCues: SharedFlow<AudioCue> = _audioCues.asSharedFlow()

    private var tickerJob: Job? = null
    private var preStartCountdownJob: Job? = null
    private var videoJob: Job? = null
    private var updateCheckJob: Job? = null
    private var lastHiitPhase: HiitPhase? = null
    private var lastCountdownSecond: Int = -1
    private var activeSessionId: String? = null
    private var activeSessionStartEpochMs: Long = 0L
    private var lastAutoSavedJumpCount: Int = 0
    private var lastAudioBeatPollMs: Long = -10_000L
    @Volatile private var lastLiveMoveAcceptedMs: Long = -10_000L
    @Volatile private var lastFusionTripCount: Int = 0
    @Volatile private var neuralTripCount: Int = 0
    @Volatile private var lastNeuralTripMs: Long = -10_000L
    @Volatile private var lastVoiceTripCueMs: Long = -10_000L
    @Volatile private var lastVoiceFormCueMs: Long = -10_000L
    @Volatile private var lastVoiceComboMilestone: Int = 0
    @Volatile private var lastVoiceFormTip: String = ""

    // Live FPS & CPU profiler counters (Zero-GC)
    private var fpsWindowStartMs: Long = 0L
    private var fpsFrameCount: Int = 0
    private var lastMeasuredFps: Int = 0
    private var lastPerfEmitMs: Long = 0L

    init {
        metricsTracker.updateAthleteProfile(initialWeightKg.toDouble(), initialRopeType)
        pacemakerSynthesizer.setBluetoothOffsetMs(initialPacemakerBtOffsetMs)
        viewModelScope.launch(Dispatchers.IO) {
            SessionDiagnosticLogger.pruneStaleSharedCache(application.applicationContext)
            historyMutex.withLock {
                if (isCleared.get()) return@withLock
                val loaded = withContext(historyDbDispatcher) {
                    historyRepository.loadSessions()
                }
                if (!isCleared.get()) {
                    applyHistoryUpdate(loaded)
                }
            }
        }
        thermalGovernor.start { tier ->
            _uiState.update {
                it.copy(thermalTier = tier)
            }
        }
        checkForUpdates(manual = false)
    }

    companion object {
        private const val KEY_START_COUNTDOWN_SEC = "start_countdown_sec"
        private const val KEY_AUTO_HIDE_CONTROLS = "auto_hide_controls"
        private const val KEY_DIAGNOSTICS_ENABLED = "diagnostics_enabled"
        private const val KEY_GESTURE_ENABLED = "gesture_control_enabled"
        private const val KEY_USER_WEIGHT_KG = "user_weight_kg"
        private const val KEY_ROPE_TYPE = "rope_type"
        private const val KEY_DAILY_GOAL_JUMPS = "daily_goal_jumps"
        private const val KEY_PACEMAKER_BT_OFFSET_MS = "pacemaker_bluetooth_offset_ms"
        private const val NEURAL_TRIP_PROB_THRESHOLD = 0.65f
        private const val NEURAL_STEP_PROB_THRESHOLD = 0.45f
        private const val NEURAL_TRIP_COOLDOWN_MS = 2_500L
        private const val VOICE_TRIP_COOLDOWN_MS = 4_000L
        private const val VOICE_FORM_COOLDOWN_MS = 12_000L
        private const val VOICE_FORM_REPEAT_COOLDOWN_MS = 24_000L
        private const val DEFAULT_FORM_COACHING_TIP = "Start moving for live AI Form Coach"
    }

    fun onAudioPermissionResult(granted: Boolean) {
        _uiState.update { it.copy(hasAudioPermission = granted) }
        syncAudioCapture()
    }

    fun notifySpeakerPlayed(durationMs: Long = 220L) {
        stftAudioEngine.notifySpeakerOutput(durationMs)
    }

    fun cycleSensorMode() {
        setSensorMode(SensorMode.nextCoreMode(_uiState.value.sensorMode))
    }

    fun setSensorMode(next: SensorMode) {
        val prev = _uiState.value.sensorMode
        DevBlackBox.logQuick("UI", "sensor_mode", "from", prev.name, "to", next.name)
        val prevCamera = prev == SensorMode.FUSION || prev == SensorMode.CAMERA_ONLY
        val nextCamera = next == SensorMode.FUSION || next == SensorMode.CAMERA_ONLY
        if (next == SensorMode.AUDIO_ONLY || next == SensorMode.POCKET_IMU) {
            _latestPose.value = null
        }
        if (prevCamera != nextCamera) {
            jumpDetector.reset()
            fusionEngine.reset()
            lastFusionTripCount = 0
            liveSignalExtractorV18.reset()
            liveTemporalCore.reset()
            liveTrickClassifierV18.reset()
            latestLiveNeuralPred = NeuralFramePrediction()
            latestLiveTemporalV18 = null
        }
        if (next != SensorMode.POCKET_IMU) {
            pocketImuHost.stop()
        }
        _uiState.update {
            it.copy(
                sensorMode = next,
                isEcoMode = if (next == SensorMode.AUDIO_ONLY || next == SensorMode.POCKET_IMU) false else it.isEcoMode
            )
        }
        if (_uiState.value.isSessionRunning) {
            WorkoutForegroundService.start(getApplication(), next)
            if (next == SensorMode.POCKET_IMU) {
                DevBlackBox.logQuick("SENSOR", "pocket_imu_start", "trigger", "setSensorMode")
                pocketImuHost.start()
            }
        }
        syncAudioCapture()
    }

    fun togglePocketImuMode() {
        val next = if (_uiState.value.sensorMode == SensorMode.POCKET_IMU) {
            SensorMode.FUSION
        } else {
            SensorMode.POCKET_IMU
        }
        setSensorMode(next)
    }

    fun cyclePacemakerMode() {
        DevBlackBox.logUiTap("cycle_pacemaker")
        val modes = PacemakerMode.entries
        val next = modes[(_uiState.value.pacemakerMode.ordinal + 1) % modes.size]
        val currentRpm = _uiState.value.pacemakerRpm
        val nextRpm = when {
            next == PacemakerMode.OFF -> 0
            else -> (if (currentRpm <= 0) 160 else currentRpm).coerceIn(30, 300)
        }
        pacemakerSynthesizer.configure(next, nextRpm)
        if (_uiState.value.isSessionRunning && next != PacemakerMode.OFF && nextRpm > 0) {
            DevBlackBox.logQuick("AUDIO", "pacemaker_state", "active", true, "mode", next.name, "rpm", nextRpm)
            pacemakerSynthesizer.start()
        } else {
            DevBlackBox.logQuick("AUDIO", "pacemaker_state", "active", false, "mode", next.name, "rpm", nextRpm)
            pacemakerSynthesizer.stop()
        }
        _uiState.update { it.copy(pacemakerMode = next, pacemakerRpm = nextRpm) }
    }

    fun setPacemakerRpm(rpm: Int) {
        if (rpm <= 0) {
            pacemakerSynthesizer.configure(PacemakerMode.OFF, 0)
            pacemakerSynthesizer.stop()
            _uiState.update { it.copy(pacemakerMode = PacemakerMode.OFF, pacemakerRpm = 0) }
            return
        }
        val activeMode = if (_uiState.value.pacemakerMode == PacemakerMode.OFF) {
            PacemakerMode.CADENCE_LOCK
        } else {
            _uiState.value.pacemakerMode
        }
        val clean = rpm.coerceIn(30, 300)
        pacemakerSynthesizer.configure(activeMode, clean)
        if (_uiState.value.isSessionRunning) {
            pacemakerSynthesizer.start()
        } else {
            pacemakerSynthesizer.stop()
        }
        _uiState.update { it.copy(pacemakerMode = activeMode, pacemakerRpm = clean) }
    }

    fun setPacemakerBluetoothOffsetMs(offsetMs: Int) {
        val clean = PacemakerSynthesizer.clampBluetoothOffsetMs(offsetMs)
        pacemakerSynthesizer.setBluetoothOffsetMs(clean)
        prefs.edit().putInt(KEY_PACEMAKER_BT_OFFSET_MS, clean).apply()
        _uiState.update { it.copy(pacemakerBluetoothOffsetMs = clean) }
    }

    fun setSkeletonStyle(style: SkeletonStyle) {
        _uiState.update { it.copy(selectedSkeletonStyle = style) }
    }

    fun setSignatureGender(gender: SignatureGender) {
        _uiState.update { it.copy(selectedSignatureGender = gender) }
    }

    fun setStudioPoseRenderMode(mode: StudioPoseRenderMode) {
        _uiState.update { it.copy(studioPoseRenderMode = mode) }
    }

    suspend fun loadLiveDiagnosticTailLines(): List<String> {
        return diagnosticLogger.flushAndReadTailLines()
    }

    fun setHeartRateDialogVisible(visible: Boolean) {
        if (visible) {
            if (_uiState.value.isSessionRunning) pauseSession()
            opticalHrScanner.reset()
        }
        _uiState.update {
            it.copy(
                showHeartRateDialog = visible,
                heartRateSnapshot = if (visible) HeartRateScanSnapshot() else it.heartRateSnapshot
            )
        }
    }

    fun feedOpticalHrSample(meanRed: Float, meanGreen: Float, timestampMs: Long = SystemClock.elapsedRealtime()) {
        val snap = opticalHrScanner.processOpticalSample(meanRed, meanGreen, timestampMs)
        _uiState.update { it.copy(heartRateSnapshot = snap) }
    }

    fun setSkillAcademyDialogVisible(visible: Boolean) {
        val sessions = _uiState.value.historySessions
        _uiState.update {
            it.copy(
                showSkillAcademyDialog = visible,
                skillNodes = SkillAcademyEngine.evaluateSkillTree(sessions),
                adaptivePlan = SkillAcademyEngine.buildAdaptivePlan(sessions)
            )
        }
    }

    fun toggleBattleArena(mode: BattleMode = BattleMode.SPEED_DUEL_30S) {
        if (_uiState.value.battleState.isActive || _uiState.value.battleState.winnerLabel != null) {
            splitBattleArena.stop()
            _uiState.update { it.copy(battleState = BattleArenaState()) }
        } else {
            splitBattleArena.start(mode)
            _uiState.update { it.copy(battleState = BattleArenaState(isActive = true, mode = mode)) }
            if (!_uiState.value.isSessionRunning) startSession()
        }
    }

    fun cycleBattleArenaMode() {
        val modes = BattleMode.entries
        val next = modes[(_uiState.value.battleState.mode.ordinal + 1) % modes.size]
        splitBattleArena.start(next)
        _uiState.update { it.copy(battleState = BattleArenaState(isActive = true, mode = next)) }
    }

    fun resetBattleArena() {
        val m = _uiState.value.battleState.mode
        splitBattleArena.start(m)
        _uiState.update { it.copy(battleState = BattleArenaState(isActive = true, mode = m)) }
    }

    private fun onPocketImuJumpFromSensor(timestampMs: Long, isDoubleUnder: Boolean) {
        viewModelScope.launch(Dispatchers.Main.immediate) {
            val currentState = _uiState.value
            if (currentState.sensorMode != SensorMode.POCKET_IMU) return@launch
            val isCountingAllowed = currentState.isSessionRunning && currentState.workoutProgress.isCountingAllowed
            if (!isCountingAllowed) return@launch

            lastLiveMoveAcceptedMs = timestampMs
            metricsTracker.recordJump(timestampMs)
            emitJumpCue(metricsTracker.jumpCount)

            val elapsedMs = metricsTracker.getElapsedMs(timestampMs)
            val progress = WorkoutModeEvaluator.evaluate(
                config = currentState.workoutConfig,
                jumpCount = metricsTracker.jumpCount,
                elapsedMs = elapsedMs
            )
            _uiState.update { state ->
                state.copy(
                    workoutProgress = progress,
                    currentMove = if (isDoubleUnder) KineticMove.DOUBLE_UNDER else KineticMove.REGULAR,
                    metrics = state.metrics.copy(
                        jumpCount = metricsTracker.jumpCount,
                        elapsedMs = elapsedMs,
                        currentRpm = metricsTracker.getCurrentRpm(timestampMs),
                        peakRpm = metricsTracker.peakRpm,
                        estimatedCalories = metricsTracker.estimatedCalories,
                        currentStreak = metricsTracker.getActiveStreak(timestampMs),
                        bestStreak = metricsTracker.bestStreak
                    )
                )
            }
            if (progress.isCompleted) {
                finishAndSaveSession(completedByTarget = true)
            }
        }
    }

    fun updateAthleteProfile(weightKg: Int, ropeType: RopeType, dailyGoalJumps: Int) {
        val cleanWeight = weightKg.coerceIn(30, 200)
        val cleanGoal = dailyGoalJumps.coerceIn(50, 20_000)
        prefs.edit()
            .putInt(KEY_USER_WEIGHT_KG, cleanWeight)
            .putString(KEY_ROPE_TYPE, ropeType.name)
            .putInt(KEY_DAILY_GOAL_JUMPS, cleanGoal)
            .apply()
        metricsTracker.updateAthleteProfile(cleanWeight.toDouble(), ropeType)
        _uiState.update {
            it.copy(
                userWeightKg = cleanWeight,
                ropeType = ropeType,
                dailyGoalJumps = cleanGoal
            )
        }
    }

    fun toggleGestureControl() {
        var nextEnabled = false
        _uiState.update { state ->
            val next = !state.isGestureControlEnabled
            nextEnabled = next
            state.copy(
                isGestureControlEnabled = next,
                gestureHoldProgress = 0f
            )
        }
        prefs.edit().putBoolean(KEY_GESTURE_ENABLED, nextEnabled).apply()
        if (!nextEnabled) touchlessController.reset()
    }

    fun toggleDoubleClapControl() {
        _uiState.update { state ->
            val next = !state.isDoubleClapEnabled
            state.copy(isDoubleClapEnabled = next)
        }
        syncAudioCapture()
    }

    fun toggleVideoShuffleMode() {
        DevBlackBox.logUiTap("studio_toggle_shuffle")
        _uiState.update {
            val nextShuffle = !it.isVideoShuffleMode
            it.copy(
                isVideoShuffleMode = nextShuffle,
                videoStudioMode = if (nextShuffle) VideoStudioMode.SHUFFLE_FOOTWORK else VideoStudioMode.AUTO_HYBRID
            )
        }
    }

    fun setVideoStudioMode(mode: VideoStudioMode) {
        DevBlackBox.logUiTap("studio_mode", mode.name)
        _uiState.update {
            it.copy(
                videoStudioMode = mode,
                isVideoShuffleMode = (mode == VideoStudioMode.SHUFFLE_FOOTWORK)
            )
        }
    }

    fun exportHistoryBackup(context: Context): Boolean {
        if (!isExportingBackup.compareAndSet(false, true)) return false
        val appCtx = context.applicationContext
        viewModelScope.launch(historyDbDispatcher) {
            try {
                if (!isCleared.get()) {
                    historyRepository.exportBackupCsvAndShare(appCtx)
                }
            } finally {
                isExportingBackup.set(false)
            }
        }
        return true
    }

    @Volatile private var lastSecondaryPoseRenderMs = Long.MIN_VALUE

    fun onPoseFrame(frame: PoseFrame) {
        if (isCleared.get()) return
        val frameEpoch = sessionEpoch.get()
        val currentState = _uiState.value
        if (currentState.sensorMode == SensorMode.AUDIO_ONLY ||
            currentState.sensorMode == SensorMode.POCKET_IMU
        ) return

        val needsSkeletonRender = currentState.showSkeletonOverlay && !(currentState.isSessionRunning && currentState.isEcoMode)
        if (needsSkeletonRender &&
            (currentState.thermalTier == ThermalTier.COOL ||
                currentState.thermalTier.shouldRenderSecondaryCanvas(frame.timestampMs, lastSecondaryPoseRenderMs))
        ) {
            lastSecondaryPoseRenderMs = frame.timestampMs
            _latestPose.value = frame
        }

        val tStartNs = if (currentState.isDiagnosticsEnabled || DevBlackBox.isEnabled) System.nanoTime() else 0L
        val nowMs = frame.timestampMs

        val isCountingAllowed = currentState.isSessionRunning && currentState.workoutProgress.isCountingAllowed
        val isShuffleMode = currentState.workoutConfig.mode == WorkoutModeType.FREESTYLE_SHUFFLE
        val result = jumpDetector.processFrame(frame, isCountingActive = isCountingAllowed)

        // Evaluate Touchless Hand-Raise Gesture & Smart Framing Assistant (Zero-GC)
        val touchlessState = touchlessController.evaluate(
            frame = frame,
            isSessionRunning = currentState.isSessionRunning,
            isCountingDown = currentState.isCountingDown,
            isAirborne = result.isAirborne,
            lastJumpAcceptedMs = lastLiveMoveAcceptedMs,
            gestureEnabled = currentState.isGestureControlEnabled
        )

        if (touchlessState.trigger == GestureTrigger.TOGGLE_SESSION) {
            val willStart = !currentState.isSessionRunning
            notifySpeakerPlayed(500L)
            _audioCues.tryEmit(AudioCue.GestureTriggered(starting = willStart))
            viewModelScope.launch(Dispatchers.Main.immediate) {
                if (!isCleared.get() && sessionEpoch.get() == frameEpoch) {
                    toggleSession()
                }
            }
            return
        }

        // [UI-03] Tracking Lost Voice Alert (debounced, Zero-GC)
        val isCameraActive = currentState.sensorMode != SensorMode.AUDIO_ONLY &&
            currentState.sensorMode != SensorMode.POCKET_IMU
        if (currentState.isSessionRunning && !currentState.isCountingDown && isCameraActive) {
            val lostCue = trackingLostController.evaluateVoiceCue(
                nowMs = nowMs,
                framingStatus = touchlessState.framingStatus,
                isCameraActive = true
            )
            if (lostCue != null) {
                notifySpeakerPlayed(1_200L)
                _audioCues.tryEmit(AudioCue.TrackingLost(lostCue))
            }
        } else {
            trackingLostController.reset()
        }

        var jumpsAccepted = 0
        var latestStyle = currentState.jumpStyle
        var latestFingerprint = currentState.fingerprint

        val useAudio = currentState.hasAudioPermission && currentState.sensorMode == SensorMode.FUSION
        val candidate = result.candidate
        val isLandingEdge = currentState.metrics.isAirborne && !result.isAirborne
        val shouldPollBeatAudio = isCountingAllowed && useAudio && (nowMs - lastAudioBeatPollMs >= 500L)

        val needFullAudioSnapshot = isCountingAllowed && useAudio &&
            (candidate != null || isLandingEdge || shouldPollBeatAudio)
        val audioSnapshot = if (needFullAudioSnapshot) {
            if (shouldPollBeatAudio) lastAudioBeatPollMs = nowMs
            stftAudioEngine.snapshotHistory()
        } else {
            emptyList()
        }

        val liveNeural = if (isCountingAllowed) {
            val hasAudioWin = useAudio && stftAudioEngine.sampleWindowFeatures(
                centerTsMs = nowMs,
                halfWindowMs = 15L,
                outWhipAndMadZ = liveAudioWindowScratch
            )
            val latestAudioWhip = if (hasAudioWin) liveAudioWindowScratch[0] else 0f
            val latestAudioMadZ = if (hasAudioWin) liveAudioWindowScratch[1] else 0f
            var temporalV18: TemporalOutput? = latestLiveTemporalV18
            liveSignalExtractorV18.extractResampledTo30Fps(
                frame = frame,
                audioHpssWhipFlux = latestAudioWhip,
                audioLocalMadZ = latestAudioMadZ,
                // [P2R-01] Pass 0f so Rust JVF8 computes the unified ankle-velocity proxy for ch[18]
                // matching VideoJumpAnalyzer Studio and Python extract_poses.py training parity.
                opticalKneeAnkleEnergy = 0f,
                opticalSubFootRopeEnergy = 0f
            ) { gridTsNs, gridChannels ->
                System.arraycopy(gridChannels, 0, liveGridFeature.channels, 0, FeatureFrame.NUM_CHANNELS)
                liveGridFeature.timestampMs = gridTsNs / 1_000_000L
                liveGridFeature.torsoScalePx = liveSignalExtractorV18.lastTorsoScalePx
                liveGridFeature.legScalePx = liveSignalExtractorV18.lastLegScalePx
                liveGridFeature.meanDistalConf = gridChannels[15]
                liveGridFeature.hasWorld3D = liveSignalExtractorV18.lastHasWorld3D
                liveGridFeature.isFrontFacing = liveSignalExtractorV18.lastIsFrontFacing
                liveGridFeature.ankleJerkNormPerSec3 = liveSignalExtractorV18.ankleJerkNormPerSec3
                liveGridFeature.landingAsymmetryNorm = liveSignalExtractorV18.landingAsymmetryNorm
                liveGridFeature.isTripJerkFlag = liveSignalExtractorV18.isTripDetectedByJerk
                liveGridFeature.isWalkingStepFlag = liveSignalExtractorV18.isWalkingStepSuspected
                liveGridFeature.wristZOffsetNorm = liveSignalExtractorV18.wristZOffsetNorm
                liveTrickClassifierV18.observeFrame(frame, liveGridFeature)
                val stepOut = liveTemporalCore.step(liveGridFeature)
                if (stepOut != null) temporalV18 = stepOut
            }
            latestLiveTemporalV18 = temporalV18
            val activeW = liveCalibMeta.activeWeight
            val baseW = 1f - activeW
            val pred = if (temporalV18 != null && !temporalV18.isDegradedFallback) {
                val safePJump = if (temporalV18.pJump.isFinite()) temporalV18.pJump.coerceIn(0f, 1f) else 0f
                val safePActive = if (temporalV18.pActive.isFinite()) temporalV18.pActive.coerceIn(0f, 1f) else 0f
                val rawCombined = safePJump * (baseW + activeW * safePActive)
                NeuralFramePrediction(
                    jumpPeakProb = safePJump,
                    activeSkippingProb = safePActive,
                    combinedVarProb = if (rawCombined.isFinite()) rawCombined.coerceIn(0f, 1f) else 0f,
                    cleanWhipEnergy = latestAudioWhip
                )
            } else {
                NeuralFramePrediction(cleanWhipEnergy = latestAudioWhip)
            }
            latestLiveNeuralPred = pred
            pred
        } else {
            latestLiveNeuralPred
        }

        if (candidate != null && isCountingAllowed) {
            if (currentState.sensorMode == SensorMode.FUSION) {
                val decision = fusionEngine.evaluateCandidate(
                    candidate = candidate,
                    audioHistory = audioSnapshot,
                    useAudioFusion = useAudio,
                    neuralVarProb = liveNeural.combinedVarProb,
                    neuralActiveProb = liveNeural.activeSkippingProb
                )
                jumpsAccepted = decision.acceptedJumps
                latestStyle = decision.jumpStyle
                latestFingerprint = decision.fingerprint
                if (DevBlackBox.isEnabled && jumpsAccepted == 0 && (nowMs - lastLiveCandidateRejectedLogMs) >= 1_000L) {
                    lastLiveCandidateRejectedLogMs = nowMs
                    DevBlackBox.log(
                        pipe = "LIVE",
                        event = "candidate_rejected",
                        details = mapOf(
                            "pVar" to liveNeural.combinedVarProb,
                            "pActive" to liveNeural.activeSkippingProb,
                            "amp" to candidate.amplitude,
                            "whip" to liveNeural.cleanWhipEnergy
                        )
                    )
                }
            } else if (result.jumpDetected) {
                jumpsAccepted = 1
            }
        }

        // [SIG-09] Feed standing head-to-ankle observations into Live PhysicalScaleCalibrator
        if (!result.isAirborne && frame.imageHeight > 0) {
            val nose = frame.landmarks[BodyLandmark.NOSE]?.takeIf {
                it.confidence.isFinite() && it.confidence >= 0.35f && it.y.isFinite()
            }
            val lAnk = frame.landmarks[BodyLandmark.LEFT_ANKLE]?.takeIf {
                it.confidence.isFinite() && it.confidence >= 0.35f && it.y.isFinite()
            }
            val rAnk = frame.landmarks[BodyLandmark.RIGHT_ANKLE]?.takeIf {
                it.confidence.isFinite() && it.confidence >= 0.35f && it.y.isFinite()
            }
            if (nose != null && (lAnk != null || rAnk != null)) {
                val ankY = when {
                    lAnk != null && rAnk != null -> 0.5f * (lAnk.y + rAnk.y)
                    lAnk != null -> lAnk.y
                    else -> rAnk!!.y
                }
                liveScaleCalibrator.observeStandingFrame(
                    noseY = nose.y,
                    ankleMidY = ankY,
                    imageHeightPx = frame.imageHeight,
                    timestampNs = frame.timestampMs * 1_000_000L
                )
            }
        }

        val kineticRes = if (isCountingAllowed) {
            val coachRes = kineticTrickCoach.processFrame(
                frame = frame,
                isAirborne = result.isAirborne,
                jumpAccepted = jumpsAccepted > 0,
                jumpAmplitude = candidate?.amplitude ?: 0f,
                audioHistory = audioSnapshot,
                isShuffleMode = isShuffleMode,
                jumpPeakTimeMs = candidate?.peakTimeMs ?: nowMs
            )
            val temporalV18 = latestLiveTemporalV18
            if (!isShuffleMode && jumpsAccepted > 0 && temporalV18 != null) {
                val peakMs = candidate?.peakTimeMs ?: nowMs
                val estFlightMs = candidate?.let {
                    if (it.flightDurationMs > 0L) it.flightDurationMs.coerceIn(80L, 650L)
                    else ((it.landTimeMs - it.peakTimeMs) * 2L).coerceIn(100L, 650L)
                } ?: 160L
                val halfWinMs = (estFlightMs * 0.6f).toLong().coerceIn(90L, 320L)
                val audioBursts = countRecentAudioBurstsInFlight(audioSnapshot, peakMs, halfWinMs)
                val visualPasses = countRecentVisualPassesInFlight(peakMs, halfWinMs)
                val v18Trick = liveTrickClassifierV18.classifyJump(
                    jumpTimestampMs = peakMs,
                    jumpAmplitude = candidate?.amplitude ?: 0f,
                    flightMs = estFlightMs,
                    audioBurstsInFlight = audioBursts,
                    visualRopePassesInFlight = visualPasses,
                    temporal = temporalV18,
                    hasWorld3D = frame.capabilities.hasWorld3D
                )
                val resolvedMove = v18Trick.top1
                val (countsCopy, comboCopy) = synchronized(liveStateLock) {
                    liveV18MoveCounts[resolvedMove] = (liveV18MoveCounts[resolvedMove] ?: 0) + jumpsAccepted
                    if (resolvedMove != KineticMove.REGULAR) {
                        if (liveV18PrevNonRegularMove != null && liveV18PrevNonRegularMove != resolvedMove) {
                            liveV18ComboCount++
                        }
                        liveV18PrevNonRegularMove = resolvedMove
                    }
                    HashMap(liveV18MoveCounts) to liveV18ComboCount
                }
                coachRes.copy(
                    currentMove = resolvedMove,
                    moveCounts = countsCopy,
                    comboCount = comboCopy
                )
            } else if (!isShuffleMode) {
                val (countsCopy, comboCopy) = synchronized(liveStateLock) {
                    if (liveV18MoveCounts.isNotEmpty()) HashMap(liveV18MoveCounts) to liveV18ComboCount else null to 0
                }
                if (countsCopy != null) {
                    coachRes.copy(
                        moveCounts = countsCopy,
                        comboCount = comboCopy
                    )
                } else {
                    coachRes
                }
            } else {
                coachRes
            }
        } else {
            null
        }

        val totalMovesAccepted = when {
            jumpsAccepted > 0 -> jumpsAccepted
            isShuffleMode && kineticRes?.shuffleStepDetected == true -> 1
            else -> 0
        }

        val beatSnapshot = if (isCountingAllowed && useAudio) {
            val snap = if (audioSnapshot.isNotEmpty()) {
                beatSyncEngine.updateFromAudio(audioSnapshot, nowMs)
            } else {
                beatSyncEngine.snapshot()
            }
            if (totalMovesAccepted > 0) {
                // Compensate causal lookahead by passing true jump peak timestamp!
                beatSyncEngine.recordMoveOnBeat(candidate?.peakTimeMs ?: nowMs)
                beatSyncEngine.snapshot()
            } else {
                snap
            }
        } else {
            currentState.beatSync
        }

        if (totalMovesAccepted > 0 && isCountingAllowed) {
            lastLiveMoveAcceptedMs = nowMs
            repeat(totalMovesAccepted) {
                metricsTracker.recordJump(nowMs)
            }
            if (DevBlackBox.isEnabled) {
                DevBlackBox.logQuick(
                    "LIVE", "jump",
                    "count", metricsTracker.jumpCount,
                    "pVar", liveNeural.combinedVarProb,
                    "style", latestStyle.name
                )
            }
            emitJumpCue(metricsTracker.jumpCount)
        }

        var updatedPerf: PerfStats? = null
        if (currentState.isDiagnosticsEnabled || DevBlackBox.isEnabled) {
            val aiUs = ((System.nanoTime() - tStartNs) / 1000L).toInt().coerceAtLeast(1)
            if (fpsWindowStartMs == 0L) fpsWindowStartMs = nowMs
            fpsFrameCount++
            val windowElapsed = nowMs - fpsWindowStartMs
            if (windowElapsed < 0L) {
                fpsWindowStartMs = nowMs
                fpsFrameCount = 0
            } else if (windowElapsed >= 1000L) {
                lastMeasuredFps = ((fpsFrameCount * 1000.0) / windowElapsed).roundToInt()
                fpsWindowStartMs = nowMs
                fpsFrameCount = 0
            }
            val rt = Runtime.getRuntime()
            val heapMb = ((rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)).toInt()
            if (DevBlackBox.isEnabled) {
                val nativeMb = (android.os.Debug.getNativeHeapAllocatedSize() / (1024L * 1024L)).toInt()
                DevBlackBox.logLiveHeartbeat(
                    fps = lastMeasuredFps,
                    poseMs = frame.inferenceMs,
                    jvxMs = aiUs / 1000f,
                    pJump = liveNeural.jumpPeakProb,
                    pActive = liveNeural.activeSkippingProb,
                    jumps = metricsTracker.jumpCount,
                    rpm = metricsTracker.getCurrentRpm(nowMs),
                    heapMb = heapMb,
                    nativeMb = nativeMb
                )
            }
            if (currentState.isDiagnosticsEnabled) {
            if (isCountingAllowed) {
                diagnosticLogger.recordFrame(
                    tsMs = nowMs,
                    fps = lastMeasuredFps,
                    aiUs = aiUs,
                    heapMb = heapMb,
                    jumps = metricsTracker.jumpCount,
                    isAirborne = result.isAirborne,
                    moveName = (kineticRes?.currentMove ?: currentState.currentMove).name,
                    formScore = (kineticRes?.formSnapshot ?: currentState.formCoach).overallScore,
                    bpm = beatSnapshot.detectedBpm,
                    syncPct = beatSnapshot.beatSyncScore,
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
                    ropeVisEnergy = maxOf(latestOpticalKneeAnkleEnergy, latestOpticalSubFootRopeEnergy),
                    cleanWhipEnergy = liveNeural.cleanWhipEnergy,
                    poseMs = frame.inferenceMs
                )
            }
            if (nowMs - lastPerfEmitMs >= 500L) {
                lastPerfEmitMs = nowMs
                updatedPerf = PerfStats(
                    liveFps = lastMeasuredFps,
                    aiProcessUs = aiUs,
                    usedHeapMb = heapMb,
                    loggedRows = diagnosticLogger.loggedRowCount(),
                    lastSavedLogPath = currentState.perfStats.lastSavedLogPath
                )
            }
            }
        }

        val activeTemporal = latestLiveTemporalV18
        val activeMove = kineticRes?.currentMove ?: currentState.currentMove
        val isNeuralAlternatingStep = activeTemporal != null &&
            !activeTemporal.isDegradedFallback &&
            (activeTemporal.pLeftStep >= NEURAL_STEP_PROB_THRESHOLD ||
                activeTemporal.pRightStep >= NEURAL_STEP_PROB_THRESHOLD)
        val isAlternatingTrick = activeMove == KineticMove.BOXER_STEP ||
            activeMove == KineticMove.HEEL_TOE ||
            activeMove == KineticMove.HIGH_KNEES ||
            activeMove.isShuffle ||
            isNeuralAlternatingStep

        // Feed every active frame (including mid-flight apex) so sub-frame parabolic refinement stays intact.
        val plyoSnap = if (isCountingAllowed) {
            val audioLandingTs = if (useAudio && isLandingEdge && audioSnapshot.isNotEmpty()) {
                findAudioLandingTimestampMs(audioSnapshot, nowMs, 35L)
            } else {
                -1L
            }
            plyometricAnalyzer.processPoseFrame(
                timestampMs = nowMs,
                isAirborne = result.isAirborne,
                poseFrame = frame,
                audioLandingTimestampMs = audioLandingTs,
                isAlternatingTrick = isAlternatingTrick
            )
        } else {
            currentState.plyometrics
        }

        // Evaluate fusion + neural pTrip autopsy and priority-gated live voice coach cues.
        val fusionTrips = fusionEngine.totalTrips
        val fusionTripTriggered = fusionTrips > lastFusionTripCount
        if (fusionTripTriggered) {
            lastFusionTripCount = fusionTrips
            lastNeuralTripMs = nowMs
        }
        val neuralTripTriggered = isCountingAllowed &&
            !fusionTripTriggered &&
            activeTemporal != null &&
            !activeTemporal.isDegradedFallback &&
            activeTemporal.pTrip >= NEURAL_TRIP_PROB_THRESHOLD &&
            metricsTracker.jumpCount >= 3 &&
            (nowMs - lastNeuralTripMs) >= NEURAL_TRIP_COOLDOWN_MS
        if (neuralTripTriggered) {
            lastNeuralTripMs = nowMs
            neuralTripCount++
        }
        val currTrips = fusionTrips + neuralTripCount
        if (DevBlackBox.isEnabled && (fusionTripTriggered || neuralTripTriggered)) {
            DevBlackBox.logQuick(
                "LIVE", "trip",
                "source", if (fusionTripTriggered) "FUSION" else "NEURAL",
                "trips", currTrips,
                "jumps", metricsTracker.jumpCount
            )
        }
        val tripDetected = fusionTripTriggered || neuralTripTriggered
        val autopsy = if (tripDetected) {
            val diagnosed = kineticTrickCoach.diagnoseTrip(nowMs)
            if (nowMs - lastVoiceTripCueMs >= VOICE_TRIP_COOLDOWN_MS) {
                lastVoiceTripCueMs = nowMs
                val causeHint = diagnosed.coachingFix.ifBlank { diagnosed.headline }
                val comboBeforeTrip = metricsTracker.getActiveStreak(nowMs)
                notifySpeakerPlayed(1_600L)
                _audioCues.tryEmit(
                    AudioCue.TripAutopsy(
                        causeHint = causeHint,
                        comboBeforeTrip = comboBeforeTrip
                    )
                )
            }
            diagnosed
        } else {
            currentState.tripAutopsy
        }

        val activeCombo = kineticRes?.comboCount ?: currentState.comboCount
        if (isCountingAllowed && activeCombo > lastVoiceComboMilestone && isComboMilestone(activeCombo)) {
            lastVoiceComboMilestone = activeCombo
            notifySpeakerPlayed(1_200L)
            _audioCues.tryEmit(
                AudioCue.ComboMilestone(
                    trickName = activeMove.label,
                    comboCount = activeCombo
                )
            )
        }

        val formSnap = kineticRes?.formSnapshot
        if (isCountingAllowed && formSnap != null && formSnap.sampleCount >= 8 && formSnap.overallScore in 1..78) {
            val tip = formSnap.coachingTip
            if (tip.isNotBlank() && tip != DEFAULT_FORM_COACHING_TIP) {
                val requiredCooldown = if (tip == lastVoiceFormTip) {
                    VOICE_FORM_REPEAT_COOLDOWN_MS
                } else {
                    VOICE_FORM_COOLDOWN_MS
                }
                if (nowMs - lastVoiceFormCueMs >= requiredCooldown) {
                    lastVoiceFormCueMs = nowMs
                    lastVoiceFormTip = tip
                    notifySpeakerPlayed(1_400L)
                    _audioCues.tryEmit(AudioCue.FormCue(tip))
                }
            }
        }

        val prevMetrics = currentState.metrics
        val moveChanged = kineticRes != null && (
            kineticRes.currentMove != currentState.currentMove ||
                kineticRes.formSnapshot.overallScore != currentState.formCoach.overallScore ||
                kineticRes.comboCount != currentState.comboCount
            )
        val beatChanged = beatSnapshot.detectedBpm != currentState.beatSync.detectedBpm ||
            beatSnapshot.beatSyncScore != currentState.beatSync.beatSyncScore
        val framingOrGestureChanged = touchlessState.framingStatus != currentState.framingStatus ||
            abs(touchlessState.gestureProgress - currentState.gestureHoldProgress) >= 0.04f ||
            (touchlessState.gestureProgress == 0f && currentState.gestureHoldProgress > 0f)
        val plyoChanged = plyoSnap !== currentState.plyometrics && plyoSnap != currentState.plyometrics

        val stateChanged = totalMovesAccepted > 0 ||
            tripDetected ||
            plyoChanged ||
            moveChanged ||
            beatChanged ||
            framingOrGestureChanged ||
            updatedPerf != null ||
            result.isAirborne != prevMetrics.isAirborne ||
            result.status != prevMetrics.detectorStatus ||
            result.calibrationProgress != prevMetrics.calibrationProgress

        if (!stateChanged) {
            return
        }

        val elapsedMs = metricsTracker.getElapsedMs(nowMs)
        val progress = WorkoutModeEvaluator.evaluate(
            config = currentState.workoutConfig,
            jumpCount = metricsTracker.jumpCount,
            elapsedMs = elapsedMs
        )
        val updatedBattle = if (currentState.battleState.isActive && isCountingAllowed) {
            val slot = splitBattleArena.nextInterleavedPlayerSlot()
            splitBattleArena.processPlayerFrame(slot, frame, elapsedMs)
        } else {
            currentState.battleState
        }

        if (isCleared.get() || sessionEpoch.get() != frameEpoch) return

        val justCompleted = currentState.isSessionRunning && progress.isCompleted

        _uiState.update { state ->
            state.copy(
                framingStatus = touchlessState.framingStatus,
                gestureHoldProgress = touchlessState.gestureProgress,
                workoutProgress = progress,
                jumpStyle = latestStyle,
                currentMove = kineticRes?.currentMove ?: state.currentMove,
                moveCounts = kineticRes?.moveCounts ?: state.moveCounts,
                comboCount = kineticRes?.comboCount ?: state.comboCount,
                formCoach = kineticRes?.formSnapshot ?: state.formCoach,
                plyometrics = plyoSnap,
                battleState = updatedBattle,
                tripAutopsy = autopsy,
                beatSync = beatSnapshot,
                perfStats = updatedPerf ?: state.perfStats,
                fingerprint = latestFingerprint,
                tripsCount = currTrips,
                metrics = state.metrics.copy(
                    jumpCount = metricsTracker.jumpCount,
                    elapsedMs = elapsedMs,
                    currentRpm = metricsTracker.getCurrentRpm(nowMs),
                    peakRpm = metricsTracker.peakRpm,
                    estimatedCalories = metricsTracker.estimatedCalories,
                    currentStreak = metricsTracker.getActiveStreak(nowMs),
                    bestStreak = metricsTracker.bestStreak,
                    isAirborne = result.isAirborne,
                    detectorStatus = result.status,
                    calibrationProgress = result.calibrationProgress
                )
            )
        }

        if (justCompleted) {
            viewModelScope.launch(Dispatchers.Main.immediate) {
                if (!isCleared.get() && sessionEpoch.get() == frameEpoch && _uiState.value.isSessionRunning) {
                    finishAndSaveSession(completedByTarget = true)
                }
            }
        }
    }

    private fun onAudioOnlyJumpFromThread(timestampMs: Long) {
        // Marshal from background STFT audio thread onto Main coroutine scope to prevent data races!
        viewModelScope.launch(Dispatchers.Main.immediate) {
            val currentState = _uiState.value
            if (currentState.sensorMode != SensorMode.AUDIO_ONLY) return@launch
            val isCountingAllowed = currentState.isSessionRunning && currentState.workoutProgress.isCountingAllowed
            if (!isCountingAllowed) return@launch

            lastLiveMoveAcceptedMs = timestampMs
            metricsTracker.recordJump(timestampMs)
            emitJumpCue(metricsTracker.jumpCount)

            val elapsedMs = metricsTracker.getElapsedMs(timestampMs)
            val progress = WorkoutModeEvaluator.evaluate(
                config = currentState.workoutConfig,
                jumpCount = metricsTracker.jumpCount,
                elapsedMs = elapsedMs
            )

            _uiState.update { state ->
                state.copy(
                    workoutProgress = progress,
                    metrics = state.metrics.copy(
                        jumpCount = metricsTracker.jumpCount,
                        elapsedMs = elapsedMs,
                        currentRpm = metricsTracker.getCurrentRpm(timestampMs),
                        peakRpm = metricsTracker.peakRpm,
                        estimatedCalories = metricsTracker.estimatedCalories,
                        currentStreak = metricsTracker.getActiveStreak(timestampMs),
                        bestStreak = metricsTracker.bestStreak
                    )
                )
            }

            if (progress.isCompleted) {
                finishAndSaveSession(completedByTarget = true)
            }
        }
    }

    private fun emitJumpCue(count: Int) {
        if (count % 10 == 0) {
            autoSaveIfNeeded()
        }
        val step = _uiState.value.workoutConfig.milestoneInterval.coerceAtLeast(5)
        if (count > 0 && count % step == 0) {
            notifySpeakerPlayed(900L)
            _audioCues.tryEmit(AudioCue.Milestone(count))
        } else {
            notifySpeakerPlayed(160L)
            _audioCues.tryEmit(AudioCue.JumpTick)
        }
    }

    fun setStartCountdownDuration(seconds: Int) {
        val sanitized = when (seconds) {
            0, 3, 5, 8 -> seconds
            else -> 3
        }
        prefs.edit().putInt(KEY_START_COUNTDOWN_SEC, sanitized).apply()
        _uiState.update { it.copy(startCountdownDurationSec = sanitized) }
    }

    fun cancelPreStartCountdown() {
        preStartCountdownJob?.cancel()
        preStartCountdownJob = null
        _uiState.update { it.copy(preStartCountdownRemaining = 0, isControlsVisible = true) }
    }

    fun toggleSession() {
        val state = _uiState.value
        DevBlackBox.logQuick("LIVE", "toggle_session", "running", state.isSessionRunning, "countdown", state.isCountingDown)
        when {
            state.isCountingDown -> cancelPreStartCountdown()
            state.isSessionRunning -> pauseSession()
            else -> startSession()
        }
    }

    private fun cancelVideoAnalysisForLiveStartIfNeeded() {
        val currentState = _uiState.value
        if (!shouldCancelStudioForLiveStart(currentState.isAnalyzingVideo, currentState.sensorMode)) {
            return
        }
        DevBlackBox.logQuick("STUDIO", "analysis_cancel_for_live", "wasAnalyzing", true, urgentFlush = true)
        videoRunToken.incrementAndGet()
        videoJob?.cancel()
        videoJob = null
        videoAnalyzer.releaseStudioSession()
        _uiState.update { state -> applyStudioCancelForLiveStart(state) }
    }

    fun startSession() {
        if (_uiState.value.isSessionRunning) return
        cancelVideoAnalysisForLiveStartIfNeeded()
        val countdownSec = _uiState.value.startCountdownDurationSec
        if (countdownSec <= 0) {
            startSessionImmediately()
            return
        }

        preStartCountdownJob?.cancel()
        preStartCountdownJob = viewModelScope.launch {
            for (sec in countdownSec downTo 1) {
                _uiState.update {
                    it.copy(
                        preStartCountdownRemaining = sec,
                        gestureHoldProgress = 0f,
                        completedSessionSummary = null
                    )
                }
                notifySpeakerPlayed(160L)
                _audioCues.tryEmit(AudioCue.CountdownTick)
                delay(1_000L)
            }
            preStartCountdownJob = null
            startSessionImmediately()
        }
    }

    private fun startSessionImmediately() {
        cancelVideoAnalysisForLiveStartIfNeeded()
        sessionEpoch.incrementAndGet()
        val nowMs = SystemClock.elapsedRealtime()
        val isFreshStart = metricsTracker.getElapsedMs(nowMs) == 0L
        metricsTracker.start(nowMs)
        lastLiveMoveAcceptedMs = nowMs
        lastCountdownSecond = -1

        val config = _uiState.value.workoutConfig
        if (isFreshStart) {
            if (_uiState.value.isDiagnosticsEnabled) {
                diagnosticLogger.startSession(
                    context = getApplication(),
                    modeLabel = config.shortLabel(),
                    sensorLabel = "${_uiState.value.sensorMode.label} (MLKIT_FAST_NV21)",
                    filePrefix = "Live"
                )
            }
            lastHiitPhase = HiitPhase.WORK
            notifySpeakerPlayed(700L)
            if (config.mode == WorkoutModeType.HIIT) {
                _audioCues.tryEmit(AudioCue.HiitWorkStart(1))
            } else {
                _audioCues.tryEmit(AudioCue.SessionStart)
            }
        }

        _uiState.update { state ->
            state.copy(
                isSessionRunning = true,
                preStartCountdownRemaining = 0,
                gestureHoldProgress = 0f,
                isControlsVisible = !state.autoHideControlsWhileActive,
                completedSessionSummary = null
            )
        }
        registerGravityCalibrator()
        WorkoutForegroundService.start(getApplication(), _uiState.value.sensorMode)
        syncAudioCapture()
        if (_uiState.value.sensorMode == SensorMode.POCKET_IMU) {
            DevBlackBox.logQuick("SENSOR", "pocket_imu_start", "trigger", "startSession")
            pocketImuHost.start()
        }
        if (_uiState.value.pacemakerMode != PacemakerMode.OFF && _uiState.value.pacemakerRpm > 0) {
            DevBlackBox.logQuick("AUDIO", "pacemaker_state", "active", true, "mode", _uiState.value.pacemakerMode.name, "rpm", _uiState.value.pacemakerRpm)
            pacemakerSynthesizer.configure(_uiState.value.pacemakerMode, _uiState.value.pacemakerRpm)
            pacemakerSynthesizer.start()
        }
        startTicker()
    }

    private fun buildRichActiveSessionSnapshot(nowMs: Long): WorkoutSession {
        val state = _uiState.value
        val totalJumps = metricsTracker.jumpCount
        val durationMs = metricsTracker.getElapsedMs(nowMs)
        var sessionId: String
        var sessionStartEpochMs: Long
        var liveMovesSnap: Map<KineticMove, Int>
        var liveComboSnap: Int
        synchronized(liveStateLock) {
            val existingId = activeSessionId
            if (existingId != null) {
                sessionId = existingId
            } else {
                val createdId = UUID.randomUUID().toString()
                activeSessionId = createdId
                activeSessionStartEpochMs = System.currentTimeMillis()
                sessionId = createdId
            }
            sessionStartEpochMs = if (activeSessionStartEpochMs > 0L) {
                activeSessionStartEpochMs
            } else {
                System.currentTimeMillis()
            }
            if (liveV18MoveCounts.isNotEmpty()) {
                liveMovesSnap = HashMap(liveV18MoveCounts)
                liveComboSnap = liveV18ComboCount
            } else {
                liveMovesSnap = emptyMap()
                liveComboSnap = 0
            }
        }
        val avgRpm = if (durationMs >= 1000L) {
            (totalJumps * 60_000.0 / durationMs).roundToInt()
        } else {
            0
        }
        val moveStrMap = LinkedHashMap<String, Int>()
        val sourceMoves = if (liveMovesSnap.isNotEmpty()) liveMovesSnap else kineticTrickCoach.snapshotMoveCounts()
        for ((m, c) in sourceMoves) {
            if (c > 0) moveStrMap[m.label] = c
        }
        val formSnap = kineticTrickCoach.currentFormSnapshot()
        val beatSnap = beatSyncEngine.snapshot()
        val plyoSnap = plyometricAnalyzer.snapshot()
        val source = when (state.sensorMode) {
            SensorMode.POCKET_IMU, SensorMode.AUDIO_ONLY -> SessionSource.NON_CAMERA
            else -> SessionSource.LIVE_CAMERA
        }
        return WorkoutSession(
            id = sessionId,
            timestampMillis = sessionStartEpochMs,
            modeLabel = "${state.workoutConfig.shortLabel()} • ${state.sensorMode.label}",
            modeType = state.workoutConfig.mode,
            jumpCount = totalJumps,
            durationMs = durationMs,
            averageRpm = avgRpm,
            peakRpm = metricsTracker.peakRpm,
            estimatedCalories = metricsTracker.estimatedCalories,
            bestStreak = metricsTracker.bestStreak,
            trips = fusionEngine.totalTrips + neuralTripCount,
            formScore = formSnap.overallScore,
            beatSyncScore = beatSnap.beatSyncScore,
            detectedBpm = beatSnap.detectedBpm,
            comboCount = if (liveMovesSnap.isNotEmpty()) liveComboSnap else kineticTrickCoach.comboCount,
            ropeTypeLabel = state.ropeType.label,
            moveBreakdown = moveStrMap,
            avgJumpHeightCm = plyoSnap.avgJumpHeightCm,
            avgGctMs = plyoSnap.avgGctMs,
            avgRsi = plyoSnap.reactiveStrengthIndex,
            postWorkoutBpm = state.heartRateSnapshot.peakBpm,
            hrr60DropBpm = state.heartRateSnapshot.hrr60DropBpm,
            topTripCause = state.tripAutopsy?.headline ?: "",
            sessionSource = source
        )
    }

    fun autoSaveIfNeeded(nowMs: Long = SystemClock.elapsedRealtime()) {
        val session = synchronized(liveStateLock) {
            val totalJumps = metricsTracker.jumpCount
            if (totalJumps == 0 || totalJumps == lastAutoSavedJumpCount) return
            lastAutoSavedJumpCount = totalJumps
            buildRichActiveSessionSnapshot(nowMs)
        }

        // Serialized non-blocking background disk persistence (zero Main-Thread jank or out-of-order UI overwrites!)
        viewModelScope.launch(Dispatchers.IO) {
            historyMutex.withLock {
                if (isCleared.get()) return@withLock
                val updated = withContext(historyDbDispatcher) {
                    historyRepository.upsertSession(session)
                }
                if (!isCleared.get()) {
                    applyHistoryUpdate(updated)
                }
            }
        }
    }

    private fun applyHistoryUpdate(updated: List<WorkoutSession>, savedLog: String? = null) {
        val stats = WorkoutHistoryRepository.computeStats(updated)
        val skills = SkillAcademyEngine.evaluateSkillTree(updated)
        val plan = SkillAcademyEngine.buildAdaptivePlan(updated)
        _uiState.update { state ->
            state.copy(
                historySessions = updated,
                cumulativeStats = stats,
                skillNodes = skills,
                adaptivePlan = plan,
                perfStats = if (savedLog != null) {
                    state.perfStats.copy(
                        loggedRows = diagnosticLogger.loggedRowCount(),
                        lastSavedLogPath = savedLog
                    )
                } else {
                    state.perfStats
                }
            )
        }
    }

    private suspend fun autoSaveDiagnosticLogSuspend(): String? = withContext(Dispatchers.IO) {
        if (!_uiState.value.isDiagnosticsEnabled || diagnosticLogger.loggedRowCount() <= 0) return@withContext null
        diagnosticLogger.autoSaveToDebugFolder(getApplication())
    }

    fun pauseSession() {
        sessionEpoch.incrementAndGet()
        DevBlackBox.logQuick("LIVE", "pause_session", "jumps", metricsTracker.jumpCount, urgentFlush = true)
        cancelPreStartCountdown()
        val nowMs = SystemClock.elapsedRealtime()
        metricsTracker.pause(nowMs)
        tickerJob?.cancel()
        tickerJob = null
        pocketImuHost.stop()
        pacemakerSynthesizer.stop()
        unregisterGravityCalibrator()
        liveSignalExtractorV18.reset()
        liveTemporalCore.reset()
        latestLiveTemporalV18 = null
        latestLiveNeuralPred = NeuralFramePrediction()
        WorkoutForegroundService.stop(getApplication())
        autoSaveIfNeeded(nowMs)
        _uiState.update { state ->
            state.copy(
                isSessionRunning = false,
                isControlsVisible = true,
                gestureHoldProgress = 0f,
                metrics = state.metrics.copy(
                    elapsedMs = metricsTracker.getElapsedMs(nowMs),
                    currentRpm = 0,
                    isAirborne = false
                )
            )
        }
        syncAudioCapture()
        viewModelScope.launch {
            val savedLog = autoSaveDiagnosticLogSuspend()
            if (savedLog != null) {
                _uiState.update { state ->
                    state.copy(
                        perfStats = state.perfStats.copy(
                            loggedRows = diagnosticLogger.loggedRowCount(),
                            lastSavedLogPath = savedLog
                        )
                    )
                }
            }
        }
    }

    fun finishAndSaveSession(completedByTarget: Boolean = false) {
        DevBlackBox.logQuick("LIVE", "finish_session", "jumps", metricsTracker.jumpCount, "byTarget", completedByTarget, urgentFlush = true)
        cancelPreStartCountdown()
        val nowMs = SystemClock.elapsedRealtime()
        metricsTracker.pause(nowMs)
        tickerJob?.cancel()
        tickerJob = null
        stftAudioEngine.stopLiveCapture()
        pocketImuHost.stop()
        pacemakerSynthesizer.stop()
        splitBattleArena.stop()
        unregisterGravityCalibrator()
        WorkoutForegroundService.stop(getApplication())

        val durationMs = metricsTracker.getElapsedMs(nowMs)
        val totalJumps = metricsTracker.jumpCount
        if (totalJumps == 0 && durationMs < 1000L) {
            resetSession()
            return
        }

        val session = buildRichActiveSessionSnapshot(nowMs)
        if (completedByTarget) {
            notifySpeakerPlayed(1500L)
            _audioCues.tryEmit(AudioCue.WorkoutCompleted(totalJumps))
        }

        jumpDetector.reset()
        fusionEngine.reset()
        liveSignalExtractorV18.reset()
        liveTemporalCore.reset()
        liveTrickClassifierV18.reset()
        liveScaleCalibrator.reset()
        sessionEpoch.incrementAndGet()
        synchronized(liveStateLock) {
            liveV18MoveCounts.clear()
            liveV18PrevNonRegularMove = null
            liveV18ComboCount = 0
            recentVisualPassHead = 0
            recentVisualPassCount = 0
            prevVisualSubFootHigh = false
            activeSessionId = null
            activeSessionStartEpochMs = 0L
            lastAutoSavedJumpCount = 0
        }
        latestOpticalKneeAnkleEnergy = 0f
        latestOpticalSubFootRopeEnergy = 0f
        latestLiveNeuralPred = NeuralFramePrediction()
        latestLiveTemporalV18 = null
        kineticTrickCoach.reset()
        plyometricAnalyzer.reset()
        touchlessController.reset()
        trackingLostController.reset()
        opticalHrScanner.reset()
        beatSyncEngine.reset()
        stftAudioEngine.reset()
        metricsTracker.reset()
        lastHiitPhase = null
        lastCountdownSecond = -1
        lastFusionTripCount = 0
        neuralTripCount = 0
        lastNeuralTripMs = -10_000L
        lastVoiceTripCueMs = -10_000L
        lastVoiceFormCueMs = -10_000L
        lastVoiceComboMilestone = 0
        lastVoiceFormTip = ""

        _uiState.update { state ->
            state.copy(
                isSessionRunning = false,
                isControlsVisible = true,
                isEcoMode = false,
                gestureHoldProgress = 0f,
                tripsCount = 0,
                currentMove = KineticMove.REGULAR,
                moveCounts = emptyMap(),
                comboCount = 0,
                formCoach = FormCoachSnapshot(),
                beatSync = BeatSyncSnapshot(),
                fingerprint = AcousticFingerprint(),
                plyometrics = PlyometricSnapshot(),
                tripAutopsy = null,
                heartRateSnapshot = HeartRateScanSnapshot(),
                battleState = BattleArenaState(),
                metrics = WorkoutMetrics(),
                workoutProgress = WorkoutProgress(),
                completedSessionSummary = session
            )
        }

        // Queue final workout persistence directly onto the FIFO single-thread historyDbExecutor
        // so it completes cleanly BEFORE onCleared()'s deferred sqliteStore.close(), even on quick exit.
        runCatching {
            historyDbExecutor.execute {
                val updatedHistory = historyRepository.upsertSession(session)
                if (!isCleared.get()) {
                    applyHistoryUpdate(updatedHistory)
                }
            }
        }
        viewModelScope.launch(Dispatchers.IO) {
            val savedLog = autoSaveDiagnosticLogSuspend()
            if (savedLog != null && !isCleared.get()) {
                _uiState.update { state ->
                    state.copy(
                        perfStats = state.perfStats.copy(
                            loggedRows = diagnosticLogger.loggedRowCount(),
                            lastSavedLogPath = savedLog
                        )
                    )
                }
            }
        }
    }

    fun resetSession() {
        sessionEpoch.incrementAndGet()
        DevBlackBox.logQuick("LIVE", "reset_session", "prevJumps", metricsTracker.jumpCount, urgentFlush = true)
        if (metricsTracker.jumpCount >= 5) {
            autoSaveIfNeeded()
        }
        cancelPreStartCountdown()
        tickerJob?.cancel()
        tickerJob = null
        stftAudioEngine.stopLiveCapture()
        pocketImuHost.stop()
        pacemakerSynthesizer.stop()
        splitBattleArena.stop()
        unregisterGravityCalibrator()
        WorkoutForegroundService.stop(getApplication())
        jumpDetector.reset()
        fusionEngine.reset()
        liveSignalExtractorV18.reset()
        liveTemporalCore.reset()
        liveTrickClassifierV18.reset()
        liveScaleCalibrator.reset()
        synchronized(liveStateLock) {
            liveV18MoveCounts.clear()
            liveV18PrevNonRegularMove = null
            liveV18ComboCount = 0
            recentVisualPassHead = 0
            recentVisualPassCount = 0
            prevVisualSubFootHigh = false
            activeSessionId = null
            activeSessionStartEpochMs = 0L
            lastAutoSavedJumpCount = 0
        }
        latestOpticalKneeAnkleEnergy = 0f
        latestOpticalSubFootRopeEnergy = 0f
        latestLiveNeuralPred = NeuralFramePrediction()
        latestLiveTemporalV18 = null
        kineticTrickCoach.reset()
        plyometricAnalyzer.reset()
        touchlessController.reset()
        trackingLostController.reset()
        opticalHrScanner.reset()
        beatSyncEngine.reset()
        stftAudioEngine.reset()
        metricsTracker.reset()
        lastHiitPhase = null
        lastCountdownSecond = -1
        lastFusionTripCount = 0
        neuralTripCount = 0
        lastNeuralTripMs = -10_000L
        lastVoiceTripCueMs = -10_000L
        lastVoiceFormCueMs = -10_000L
        lastVoiceComboMilestone = 0
        lastVoiceFormTip = ""
        _uiState.update { state ->
            state.copy(
                isSessionRunning = false,
                isControlsVisible = true,
                isEcoMode = false,
                gestureHoldProgress = 0f,
                tripsCount = 0,
                currentMove = KineticMove.REGULAR,
                moveCounts = emptyMap(),
                comboCount = 0,
                formCoach = FormCoachSnapshot(),
                beatSync = BeatSyncSnapshot(),
                fingerprint = AcousticFingerprint(),
                plyometrics = PlyometricSnapshot(),
                tripAutopsy = null,
                heartRateSnapshot = HeartRateScanSnapshot(),
                battleState = BattleArenaState(),
                completedSessionSummary = null,
                metrics = WorkoutMetrics(),
                workoutProgress = WorkoutProgress()
            )
        }
        viewModelScope.launch {
            val savedLog = autoSaveDiagnosticLogSuspend()
            if (savedLog != null) {
                _uiState.update { state ->
                    state.copy(
                        perfStats = state.perfStats.copy(
                            loggedRows = diagnosticLogger.loggedRowCount(),
                            lastSavedLogPath = savedLog
                        )
                    )
                }
            }
        }
    }

    // --- Video Studio Analysis ---

    fun openVideoSheet() {
        DevBlackBox.logUiTap("studio_open")
        cancelPreStartCountdown()
        if (_uiState.value.isSessionRunning) pauseSession()
        _uiState.update {
            it.copy(
                showVideoSheet = true,
                videoError = null
            )
        }
        syncAudioCapture()
    }

    /**
     * Called when navigating away from the Video tab via the bottom navigation bar.
     * Keeps any active VAR analysis running in the background and preserves finished results
     * so accidentally tapping Workout or History never cancels an in-progress VAR scan.
     */
    fun leaveVideoTab() {
        DevBlackBox.logUiTap("studio_leave", "analyzing=${_uiState.value.isAnalyzingVideo}")
        val isRunning = videoJob?.isActive == true
        if (!isRunning) {
            videoAnalyzer.releaseStudioSession()
        }
        _uiState.update { it.copy(showVideoSheet = false) }
        syncAudioCapture()
    }

    fun closeVideoSheet() {
        videoRunToken.incrementAndGet()
        videoJob?.cancel()
        videoJob = null
        videoAnalyzer.releaseStudioSession()
        _uiState.update {
            it.copy(
                showVideoSheet = false,
                isAnalyzingVideo = false,
                videoProgress = null,
                videoQueueIndex = 0,
                videoQueueTotal = 0
            )
        }
        syncAudioCapture()
    }

    fun toggleStudioPrecisionTier() {
        DevBlackBox.logUiTap("studio_precision_tier", if (_uiState.value.studioPrecisionTier == StudioPrecisionTier.HEAVY_VAR) "FAST_HYBRID" else "HEAVY_VAR")
        _uiState.update { state ->
            val next = if (state.studioPrecisionTier == StudioPrecisionTier.HEAVY_VAR) {
                StudioPrecisionTier.FAST_HYBRID
            } else {
                StudioPrecisionTier.HEAVY_VAR
            }
            state.copy(studioPrecisionTier = next)
        }
    }

    fun cancelVideoAnalysis() {
        DevBlackBox.logQuick("STUDIO", "analysis_cancel", "wasAnalyzing", _uiState.value.isAnalyzingVideo, urgentFlush = true)
        videoRunToken.incrementAndGet()
        videoJob?.cancel()
        videoJob = null
        _uiState.update {
            it.copy(
                isAnalyzingVideo = false,
                videoProgress = null,
                videoError = "Analysis canceled."
            )
        }
    }

    fun shareVideoDebugLogs(context: Context): Boolean {
        DevBlackBox.logUiTap("studio_share_debug_logs")
        val state = _uiState.value
        val files = buildList {
            for (r in state.batchCompletedResults) {
                r.debugLogFile?.let { add(it) }
            }
            state.videoResult?.debugLogFile?.let { add(it) }
        }
        if (files.isEmpty()) return false
        val appCtx = context.applicationContext
        viewModelScope.launch(Dispatchers.IO) {
            SessionDiagnosticLogger.shareLogsOrBatchZip(appCtx, files)
        }
        return true
    }

    fun exportActiveLearningFix(
        context: Context,
        centerTimestampMs: Long,
        label: CorrectionLabel,
        userConsentConfirmed: Boolean
    ): Boolean {
        if (!userConsentConfirmed) return false
        val features = _uiState.value.videoResult?.featureFrames.orEmpty()
        if (features.isEmpty()) return false
        val appCtx = context.applicationContext
        viewModelScope.launch(Dispatchers.IO) {
            ActiveLearningFixExporter.exportAndShare(
                context = appCtx,
                features = features,
                centerTimestampMs = centerTimestampMs,
                label = label,
                userConsentConfirmed = true
            )
        }
        return true
    }

    fun analyzeMp4Video(uri: Uri, fileName: String) {
        DevBlackBox.logQuick("STUDIO", "analysis_start", "file", fileName, "tier", _uiState.value.studioPrecisionTier.name, "mode", _uiState.value.videoStudioMode.name, urgentFlush = true)
        analyzeMultipleVideos(listOf(uri to fileName))
    }

    fun analyzeMultipleVideos(videos: List<Pair<Uri, String>>) {
        if (videos.isEmpty()) return
        val prevJob = videoJob
        val runToken = videoRunToken.incrementAndGet()
        val totalCount = videos.size
        val stateSnap = _uiState.value
        val studioMode = stateSnap.videoStudioMode
        val precisionTier = stateSnap.studioPrecisionTier
        val shuffleEnabled = (studioMode == VideoStudioMode.SHUFFLE_FOOTWORK)
        val weightKg = stateSnap.userWeightKg.toDouble()
        val ropeType = stateSnap.ropeType

        _uiState.update {
            it.copy(
                showVideoSheet = true,
                isAnalyzingVideo = true,
                videoResult = null,
                videoError = null,
                videoQueueIndex = 1,
                videoQueueTotal = totalCount,
                batchCompletedResults = emptyList(),
                videoProgress = VideoAnalysisProgress("Starting ${precisionTier.label} analysis...", 0.02f, 0)
            )
        }

        videoJob = viewModelScope.launch {
            prevJob?.cancelAndJoin()
            videoMutex.withLock {
                if (!isActive || videoRunToken.get() != runToken) return@withLock
                val completed = mutableListOf<VideoAnalysisResult>()
                var lastError: String? = null
                try {
            for ((idx, entry) in videos.withIndex()) {
                if (!isActive || videoRunToken.get() != runToken) break
                val (uri, fileName) = entry
                val currentNum = idx + 1
                _uiState.update {
                    it.copy(
                        videoQueueIndex = currentNum,
                        videoQueueTotal = totalCount,
                        videoError = null,
                        videoProgress = VideoAnalysisProgress(
                            stage = if (totalCount > 1) "[$currentNum/$totalCount] ${precisionTier.label}: $fileName..." else "Starting ${precisionTier.label}...",
                            fraction = 0.02f,
                            currentJumps = 0
                        )
                    )
                }

                try {
                    val result = videoAnalyzer.analyzeVideo(
                        uri = uri,
                        fileName = fileName,
                        enableDebugLog = true,
                        isShuffleMode = shuffleEnabled,
                        studioMode = studioMode,
                        precisionTier = precisionTier,
                        userWeightKg = weightKg,
                        ropeType = ropeType
                    ) { prog ->
                        if (videoRunToken.get() == runToken) {
                            _uiState.update { it.copy(videoProgress = prog) }
                        }
                    }
                    if (videoRunToken.get() != runToken) break
                    completed.add(result)

                    if (result.jumpCount > 0) {
                        val moveStrMap = LinkedHashMap<String, Int>()
                        for ((m, c) in result.moveCounts) {
                            if (c > 0) moveStrMap[m.label] = c
                        }
                        val videoModeLabel = when {
                            shuffleEnabled -> "Video • Shuffle & Tricks"
                            else -> "Video • ${result.style.label}"
                        }
                        val autoSession = WorkoutSession(
                            id = UUID.randomUUID().toString(),
                            timestampMillis = System.currentTimeMillis(),
                            modeLabel = videoModeLabel,
                            modeType = when {
                                shuffleEnabled -> WorkoutModeType.FREESTYLE_SHUFFLE
                                else -> WorkoutModeType.FREE
                            },
                            jumpCount = result.jumpCount,
                            durationMs = result.durationMs,
                            averageRpm = result.averageRpm,
                            peakRpm = result.peakRpm,
                            estimatedCalories = result.estimatedCalories,
                            bestStreak = result.bestStreak,
                            trips = result.trips,
                            formScore = result.formScore,
                            beatSyncScore = result.beatSyncScore,
                            detectedBpm = result.detectedBpm,
                            comboCount = result.comboCount,
                            ropeTypeLabel = ropeType.label,
                            moveBreakdown = moveStrMap,
                            avgJumpHeightCm = result.plyometrics.avgJumpHeightCm,
                            avgGctMs = result.plyometrics.avgGctMs,
                            avgRsi = result.plyometrics.reactiveStrengthIndex,
                            sessionSource = SessionSource.VIDEO_STUDIO
                        )
                        withContext(Dispatchers.IO) {
                            historyMutex.withLock {
                                if (!isCleared.get()) {
                                    val list = withContext(historyDbDispatcher) {
                                        historyRepository.upsertSession(autoSession)
                                    }
                                    if (!isCleared.get()) {
                                        applyHistoryUpdate(list)
                                    }
                                }
                            }
                        }
                    }
                    if (videoRunToken.get() == runToken) {
                        _uiState.update {
                            it.copy(
                                videoResult = result,
                                batchCompletedResults = completed.toList()
                            )
                        }
                    }
                } catch (ce: CancellationException) {
                    throw ce
                } catch (e: Exception) {
                    val savedErrLog = withContext(Dispatchers.IO) {
                        SessionDiagnosticLogger.saveErrorLog(getApplication(), "VideoStudio", fileName, e)
                    }
                    val logSuffix = if (savedErrLog != null) "\nFull log saved: $savedErrLog" else ""
                    lastError = "Failed on $fileName: ${e.localizedMessage ?: e.javaClass.simpleName}$logSuffix"
                }
            }

            if (videoRunToken.get() == runToken) {
                _uiState.update {
                    it.copy(
                        isAnalyzingVideo = false,
                        videoProgress = null,
                        videoError = lastError,
                        batchCompletedResults = completed.toList()
                    )
                }
            }
                } finally {
                    if (!isCleared.get() && !_uiState.value.showVideoSheet && videoRunToken.get() == runToken) {
                        videoAnalyzer.releaseStudioSession()
                    }
                }
            }
        }
    }

    fun saveVideoResultToHistory(result: VideoAnalysisResult) {
        _uiState.update {
            it.copy(
                showVideoSheet = false,
                videoResult = null
            )
        }
    }

    fun updateWorkoutConfig(newConfig: WorkoutConfig) {
        DevBlackBox.logQuick("UI", "workout_config", "mode", newConfig.mode.name)
        resetSession()
        _uiState.update { it.copy(workoutConfig = newConfig, showModeSheet = false) }
    }

    fun toggleCamera() {
        DevBlackBox.logUiTap("toggle_camera")
        jumpDetector.reset()
        fusionEngine.reset()
        lastFusionTripCount = 0
        liveSignalExtractorV18.reset()
        liveTemporalCore.reset()
        liveTrickClassifierV18.reset()
        liveScaleCalibrator.reset()
        synchronized(liveStateLock) {
            recentVisualPassHead = 0
            recentVisualPassCount = 0
            prevVisualSubFootHigh = false
        }
        latestOpticalKneeAnkleEnergy = 0f
        latestOpticalSubFootRopeEnergy = 0f
        latestLiveNeuralPred = NeuralFramePrediction()
        latestLiveTemporalV18 = null
        kineticTrickCoach.reset()
        plyometricAnalyzer.reset()
        touchlessController.reset()
        trackingLostController.reset()
        _latestPose.value = null
        _uiState.update { state ->
            val nextLens = if (state.lensFacing == CameraSelector.LENS_FACING_FRONT) {
                CameraSelector.LENS_FACING_BACK
            } else {
                CameraSelector.LENS_FACING_FRONT
            }
            state.copy(lensFacing = nextLens, gestureHoldProgress = 0f)
        }
    }

    fun toggleSkeletonOverlay() {
        var nextShow = false
        _uiState.update { state ->
            val next = !state.showSkeletonOverlay
            nextShow = next
            state.copy(showSkeletonOverlay = next)
        }
        if (!nextShow) _latestPose.value = null
    }

    fun toggleAudio() {
        _uiState.update { it.copy(isAudioEnabled = !it.isAudioEnabled) }
    }

    fun toggleEcoMode() {
        var nextEcoValue = false
        _uiState.update { state ->
            val nextEco = !state.isEcoMode
            nextEcoValue = nextEco
            state.copy(isEcoMode = nextEco)
        }
        DevBlackBox.logUiTap("toggle_eco_mode", nextEcoValue.toString())
        if (nextEcoValue) _latestPose.value = null
    }

    fun toggleDiagnostics() {
        DevBlackBox.logUiTap("toggle_diagnostics", (!_uiState.value.isDiagnosticsEnabled).toString())
        var enabledNow = false
        var modeLabel = ""
        var sensorLabel = ""
        _uiState.update { state ->
            val next = !state.isDiagnosticsEnabled
            enabledNow = next
            modeLabel = state.workoutConfig.shortLabel()
            sensorLabel = state.sensorMode.label
            state.copy(
                isDiagnosticsEnabled = next,
                perfStats = if (next) state.perfStats else PerfStats()
            )
        }
        prefs.edit().putBoolean(KEY_DIAGNOSTICS_ENABLED, enabledNow).apply()
        if (enabledNow) {
            diagnosticLogger.startSession(
                context = getApplication(),
                modeLabel = modeLabel,
                sensorLabel = sensorLabel,
                filePrefix = "Live"
            )
        }
    }

    fun exportAndShareDiagnosticLog(context: Context): Boolean {
        if (diagnosticLogger.loggedRowCount() <= 0) return false
        if (!isExportingDiagnostic.compareAndSet(false, true)) return false
        val appCtx = context.applicationContext
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val file = diagnosticLogger.exportToFile(appCtx) ?: return@launch
                withContext(Dispatchers.Main.immediate) {
                    diagnosticLogger.shareLogFile(appCtx, file)
                }
            } finally {
                isExportingDiagnostic.set(false)
            }
        }
        return true
    }

    fun toggleAutoHideControls() {
        var nextAutoHideValue = false
        _uiState.update { state ->
            val nextAutoHide = !state.autoHideControlsWhileActive
            nextAutoHideValue = nextAutoHide
            state.copy(
                autoHideControlsWhileActive = nextAutoHide,
                isControlsVisible = if (state.isSessionRunning) !nextAutoHide else true
            )
        }
        prefs.edit().putBoolean(KEY_AUTO_HIDE_CONTROLS, nextAutoHideValue).apply()
    }

    fun toggleControlsVisibility() {
        _uiState.update { state ->
            if (!state.isSessionRunning) state else state.copy(isControlsVisible = !state.isControlsVisible)
        }
    }

    fun checkForUpdates(manual: Boolean = true) {
        if (_uiState.value.isCheckingUpdate || updateCheckJob?.isActive == true) return
        updateCheckJob?.cancel()
        updateCheckJob = viewModelScope.launch {
            if (manual) {
                _uiState.update {
                    it.copy(isCheckingUpdate = true, updateStatusMessage = "Checking GitHub Releases...")
                }
            }
            when (val result = AppUpdateChecker.checkForUpdate(BuildConfig.VERSION_NAME)) {
                is UpdateCheckResult.UpdateAvailable -> {
                    _uiState.update {
                        it.copy(
                            isCheckingUpdate = false,
                            availableUpdate = result.release,
                            showUpdateDialog = true,
                            updateStatusMessage = "New update v${result.release.versionName} available!"
                        )
                    }
                }
                is UpdateCheckResult.UpToDate -> {
                    _uiState.update {
                        it.copy(
                            isCheckingUpdate = false,
                            availableUpdate = null,
                            updateStatusMessage = if (manual) "You're on the latest version (v${result.currentVersion})" else null
                        )
                    }
                }
                is UpdateCheckResult.Error -> {
                    _uiState.update {
                        it.copy(
                            isCheckingUpdate = false,
                            updateStatusMessage = if (manual) "Couldn't check updates (offline or network error)" else null
                        )
                    }
                }
            }
        }
    }

    fun dismissUpdateDialog() {
        _uiState.update { it.copy(showUpdateDialog = false) }
    }

    fun openUpdateDialog() {
        if (_uiState.value.availableUpdate != null) {
            _uiState.update { it.copy(showUpdateDialog = true) }
        }
    }

    fun setShowModeSheet(show: Boolean) {
        _uiState.update { it.copy(showModeSheet = show) }
    }

    fun dismissSummaryDialog() {
        _uiState.update { it.copy(completedSessionSummary = null) }
    }

    fun deleteHistorySession(sessionId: String) {
        viewModelScope.launch(Dispatchers.IO) {
            historyMutex.withLock {
                if (isCleared.get()) return@withLock
                val updated = withContext(historyDbDispatcher) {
                    historyRepository.deleteSession(sessionId)
                }
                if (!isCleared.get()) {
                    applyHistoryUpdate(updated)
                }
            }
        }
    }

    private fun syncAudioCapture() {
        val state = _uiState.value
        val needsWorkoutMic = state.isSessionRunning &&
            state.hasAudioPermission &&
            (state.sensorMode == SensorMode.FUSION || state.sensorMode == SensorMode.AUDIO_ONLY)
        val needsClapMic = state.isDoubleClapEnabled && state.hasAudioPermission && !state.showVideoSheet

        if (needsWorkoutMic || needsClapMic) {
            val audioOnlyCallback: ((Long) -> Unit)? = if (state.isSessionRunning && state.sensorMode == SensorMode.AUDIO_ONLY) {
                { ts -> onAudioOnlyJumpFromThread(ts) }
            } else {
                null
            }
            val clapCallback: (() -> Unit)? = if (state.isDoubleClapEnabled) {
                {
                    viewModelScope.launch(Dispatchers.Main.immediate) {
                        // Only allow double-clap pause when quiet or idle to avoid fast rope whip false pauses
                        val now = SystemClock.elapsedRealtime()
                        val st = _uiState.value
                        if (!st.isSessionRunning || (now - lastLiveMoveAcceptedMs) > 1_300L) {
                            toggleSession()
                        }
                    }
                }
            } else {
                null
            }
            if (lastAudioCaptureLogged != true) {
                lastAudioCaptureLogged = true
                DevBlackBox.logQuick("AUDIO", "mic_capture", "active", true, "mode", state.sensorMode.name, "clap", clapCallback != null)
            }
            stftAudioEngine.startLiveCapture(
                onAudioOnlyJump = audioOnlyCallback,
                onDoubleClap = clapCallback
            )
        } else {
            if (lastAudioCaptureLogged == true) {
                lastAudioCaptureLogged = false
                DevBlackBox.logQuick("AUDIO", "mic_capture", "active", false, "mode", state.sensorMode.name)
            }
            stftAudioEngine.stopLiveCapture()
        }
    }

    private fun startTicker() {
        tickerJob?.cancel()
        tickerJob = viewModelScope.launch {
            while (isActive) {
                delay(500L)
                val currentState = _uiState.value
                if (!currentState.isSessionRunning) continue

                val nowMs = SystemClock.elapsedRealtime()
                val elapsedMs = metricsTracker.getElapsedMs(nowMs)
                val progress = WorkoutModeEvaluator.evaluate(
                    config = currentState.workoutConfig,
                    jumpCount = metricsTracker.jumpCount,
                    elapsedMs = elapsedMs
                )

                if (currentState.workoutConfig.mode == WorkoutModeType.HIIT && !progress.isCompleted) {
                    if (lastHiitPhase != null && progress.hiitPhase != lastHiitPhase) {
                        notifySpeakerPlayed(800L)
                        if (progress.hiitPhase == HiitPhase.REST) {
                            _audioCues.tryEmit(AudioCue.HiitRestStart)
                        } else {
                            _audioCues.tryEmit(AudioCue.HiitWorkStart(progress.currentRound))
                        }
                    }
                    lastHiitPhase = progress.hiitPhase
                }

                progress.remainingMs?.let { remMs ->
                    val remSec = ((remMs + 999L) / 1000L).toInt()
                    if (remSec in 1..3 && remSec != lastCountdownSecond && !progress.isCompleted) {
                        lastCountdownSecond = remSec
                        notifySpeakerPlayed(160L)
                        _audioCues.tryEmit(AudioCue.CountdownTick)
                    } else if (remSec > 3) {
                        lastCountdownSecond = -1
                    }
                }

                if (progress.isCompleted) {
                    finishAndSaveSession(completedByTarget = true)
                    break
                }

                _uiState.update { state ->
                    if (!state.isSessionRunning) return@update state
                    state.copy(
                        workoutProgress = progress,
                        metrics = state.metrics.copy(
                            elapsedMs = elapsedMs,
                            currentRpm = metricsTracker.getCurrentRpm(nowMs),
                            currentStreak = metricsTracker.getActiveStreak(nowMs)
                        )
                    )
                }
            }
        }
    }

    fun onAppBackgrounded() {
        autoSaveIfNeeded()
        val state = _uiState.value
        val allowBackgroundSensor = state.isSessionRunning &&
            (state.sensorMode == SensorMode.POCKET_IMU || state.sensorMode == SensorMode.AUDIO_ONLY || state.isEcoMode)
        if (!allowBackgroundSensor) {
            if (state.isSessionRunning) {
                pauseSession()
            } else {
                cancelPreStartCountdown()
                stftAudioEngine.stopLiveCapture()
                pocketImuHost.stop()
                pacemakerSynthesizer.stop()
            }
            unregisterGravityCalibrator()
            WorkoutForegroundService.stop(getApplication())
        }
    }

    fun onAppForegrounded() {
        syncAudioCapture()
    }

    override fun onCleared() {
        isCleared.set(true)
        sessionEpoch.incrementAndGet()
        videoRunToken.incrementAndGet()
        super.onCleared()
        tickerJob?.cancel()
        preStartCountdownJob?.cancel()
        videoJob?.cancel()
        updateCheckJob?.cancel()
        stftAudioEngine.stopLiveCapture()
        pocketImuHost.stop()
        pacemakerSynthesizer.release()
        unregisterGravityCalibrator()
        WorkoutForegroundService.stop(getApplication())
        liveTemporalCore.close()
        thermalGovernor.stop()
        videoAnalyzer.shutdown()
        runCatching {
            historyDbExecutor.execute {
                runCatching { sqliteStore.close() }
            }
            historyDbExecutor.shutdown()
        }
    }
}

internal fun shouldCancelStudioForLiveStart(
    isAnalyzingVideo: Boolean,
    sensorMode: SensorMode
): Boolean = isAnalyzingVideo &&
    (sensorMode == SensorMode.FUSION || sensorMode == SensorMode.CAMERA_ONLY)

internal fun applyStudioCancelForLiveStart(state: JumpRopeUiState): JumpRopeUiState =
    if (shouldCancelStudioForLiveStart(state.isAnalyzingVideo, state.sensorMode)) {
        state.copy(
            isAnalyzingVideo = false,
            videoProgress = null,
            videoQueueIndex = 0,
            videoQueueTotal = 0,
            videoError = "Studio analysis stopped to free camera for live workout."
        )
    } else {
        state
    }


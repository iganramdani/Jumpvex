package com.jumpropeai.ui

import com.jumpropeai.debug.DevBlackBox

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import androidx.camera.core.CameraSelector
import android.provider.OpenableColumns
import android.view.WindowManager
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.displayCutoutPadding
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.VolumeUp
import androidx.compose.material.icons.rounded.AccessibilityNew
import androidx.compose.material.icons.rounded.Bedtime
import androidx.compose.material.icons.rounded.Cameraswitch
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.FitnessCenter
import androidx.compose.material.icons.rounded.GraphicEq
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.KeyboardArrowDown
import androidx.compose.material.icons.rounded.Movie
import androidx.compose.material.icons.rounded.PanTool
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.Person
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.SystemUpdate
import androidx.compose.material.icons.rounded.Timer
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.jumpropeai.BuildConfig
import com.jumpropeai.ai.DetectorStatus
import androidx.compose.foundation.border
import com.jumpropeai.ai.FramingStatus
import com.jumpropeai.system.TrackingLostFeedbackController
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.audio.AudioFeedbackManager
import com.jumpropeai.audio.PacemakerMode
import com.jumpropeai.data.WorkoutSession
import com.jumpropeai.metrics.RopeType
import com.jumpropeai.ui.components.CameraPreview
import com.jumpropeai.ui.components.CategorizedWorkoutSettingsSheet
import com.jumpropeai.ui.components.HistoryTabScreen
import com.jumpropeai.ui.components.SettingsCategory
import com.jumpropeai.ui.components.OpticalHeartRateDialog
import com.jumpropeai.ui.components.PoseOverlay
import com.jumpropeai.ui.components.SessionSummaryDialog
import com.jumpropeai.ui.components.ShareCardDialog
import com.jumpropeai.ui.components.SkillAcademyDialog
import com.jumpropeai.ui.components.SplitBattleArenaBanner
import com.jumpropeai.ui.components.VideoAnalyzerScreen
import com.jumpropeai.ui.components.WorkoutModeSheet
import com.jumpropeai.ui.theme.DeepMidnight
import com.jumpropeai.ui.theme.IceMint
import com.jumpropeai.data.SessionSource
import com.jumpropeai.system.ThermalTier
import com.jumpropeai.ui.components.LiveLogDialog
import com.jumpropeai.ui.shared.SignatureGender
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.theme.IceMintGlow
import com.jumpropeai.ui.theme.IceMintSoft
import com.jumpropeai.ui.theme.MidnightBorder
import com.jumpropeai.ui.theme.MidnightElevated
import com.jumpropeai.ui.theme.MidnightGlass
import com.jumpropeai.ui.theme.MidnightSurface
import com.jumpropeai.ui.theme.TextPrimary
import com.jumpropeai.ui.theme.TextSecondary
import com.jumpropeai.update.AppReleaseInfo
import com.jumpropeai.video.VideoTelemetryEvent
import com.jumpropeai.workout.HiitPhase
import com.jumpropeai.workout.WorkoutModeType
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.StateFlow
import java.util.Locale
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

private enum class MainTab(val label: String, val icon: ImageVector) {
    LATIHAN("Workout", Icons.Rounded.FitnessCenter),
    VIDEO("Video", Icons.Rounded.Movie),
    RIWAYAT("History", Icons.Rounded.History)
}

private data class ShareCardRequest(
    val session: WorkoutSession,
    val backdrop: Bitmap? = null,
    val styleLabel: String? = null,
    val sourceVideoUri: Uri? = null,
    val telemetryEvents: List<VideoTelemetryEvent> = emptyList(),
    val poseFrames: List<PoseFrame> = emptyList(),
    val skeletonStyle: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME,
    val signatureGender: SignatureGender = SignatureGender.AUTO
)

private val CoachingAmber = Color(0xFFF59E0B)

private data class LiveCoachingCue(
    val message: String,
    val isWarning: Boolean
)

@Composable
fun JumpRopeScreen(viewModel: JumpRopeViewModel) {
    val context = LocalContext.current
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val currentAudioEnabled by rememberUpdatedState(uiState.isAudioEnabled)

    var selectedTab by remember { mutableStateOf(MainTab.LATIHAN) }
    var showSettingsSheet by remember { mutableStateOf(false) }
    var settingsInitialCategory by remember { mutableStateOf(SettingsCategory.ATHLETE) }
    var showLiveLogDialog by remember { mutableStateOf(false) }

    val audioManager = remember { AudioFeedbackManager(context) }
    DisposableEffect(Unit) {
        onDispose { audioManager.release() }
    }
    LaunchedEffect(viewModel) {
        viewModel.audioCues.collect { cue ->
            audioManager.play(cue, enabled = currentAudioEnabled)
        }
    }

    // Dim screen brightness strictly AFTER Play starts in AMOLED Eco or Audio-Only Eco Mode
    val isRunningEco = uiState.isSessionRunning && uiState.isEcoMode
    val shouldDimScreen = selectedTab == MainTab.LATIHAN &&
        (isRunningEco || (uiState.sensorMode == SensorMode.AUDIO_ONLY && uiState.isSessionRunning))
    DisposableEffect(shouldDimScreen) {
        val window = context.findActivity()?.window
        if (window != null) {
            val params = window.attributes
            params.screenBrightness = if (shouldDimScreen) {
                0.08f
            } else {
                WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
            }
            window.attributes = params
        }
        onDispose {
            val w = context.findActivity()?.window
            if (w != null) {
                val params = w.attributes
                params.screenBrightness = WindowManager.LayoutParams.BRIGHTNESS_OVERRIDE_NONE
                w.attributes = params
            }
        }
    }

    // [UI-05] Keep screen awake & lock orientation during 3-2-1 countdown and active workout
    // so MIUI/HyperOS does not dim/sleep the display and accidental rotation cannot interrupt CameraX.
    val shouldLockScreen = shouldLockScreenForWorkout(
        isCountingDown = uiState.isCountingDown,
        isSessionRunning = uiState.isSessionRunning
    )
    val screenLockController = remember { WorkoutScreenLockController() }
    DisposableEffect(shouldLockScreen) {
        val activity = context.findActivity()
        if (activity != null) {
            val target = ActivityScreenLockTarget(activity)
            if (shouldLockScreen) {
                screenLockController.acquire(target)
            } else {
                screenLockController.release(target)
            }
        }
        onDispose {
            val a = context.findActivity()
            if (a != null) {
                screenLockController.release(ActivityScreenLockTarget(a))
            }
        }
    }

    val lifecycleOwner = LocalLifecycleOwner.current
    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }

    DisposableEffect(lifecycleOwner, context) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                hasCameraPermission = ContextCompat.checkSelfPermission(
                    context,
                    Manifest.permission.CAMERA
                ) == PackageManager.PERMISSION_GRANTED
                val micGranted = ContextCompat.checkSelfPermission(
                    context,
                    Manifest.permission.RECORD_AUDIO
                ) == PackageManager.PERMISSION_GRANTED
                viewModel.onAudioPermissionResult(micGranted)
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    val permissionsLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestMultiplePermissions()
    ) { results ->
        hasCameraPermission = results[Manifest.permission.CAMERA] ?: hasCameraPermission
        val micGranted = results[Manifest.permission.RECORD_AUDIO]
            ?: (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED)
        viewModel.onAudioPermissionResult(micGranted)
    }

    val requiredPermissions = remember {
        buildList {
            add(Manifest.permission.CAMERA)
            add(Manifest.permission.RECORD_AUDIO)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                add(Manifest.permission.POST_NOTIFICATIONS)
            }
        }.toTypedArray()
    }

    val videoPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenMultipleDocuments()
    ) { uris: List<Uri> ->
        if (uris.isNotEmpty()) {
            uris.forEach { uri ->
                runCatching {
                    context.contentResolver.takePersistableUriPermission(
                        uri,
                        Intent.FLAG_GRANT_READ_URI_PERMISSION
                    )
                }
            }
            val entries = uris.map { uri -> uri to context.resolveDisplayName(uri) }
            selectedTab = MainTab.VIDEO
            viewModel.analyzeMultipleVideos(entries)
        }
    }

    LaunchedEffect(Unit) {
        val micGranted = ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        val notifGranted = Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
            ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) ==
            PackageManager.PERMISSION_GRANTED
        viewModel.onAudioPermissionResult(micGranted)
        if (!hasCameraPermission || !micGranted || !notifGranted) {
            permissionsLauncher.launch(requiredPermissions)
        }
    }

    var shareCardTarget by remember { mutableStateOf<ShareCardRequest?>(null) }

    // [UI-11] Predictive BackHandler guarding active workout, countdown, or video analysis
    BackHandler(
        enabled = uiState.isSessionRunning || uiState.isCountingDown || uiState.isAnalyzingVideo
    ) {
        when {
            uiState.isAnalyzingVideo -> viewModel.cancelVideoAnalysis()
            uiState.isCountingDown -> viewModel.pauseSession()
            uiState.isSessionRunning -> viewModel.pauseSession()
        }
    }

    val showBottomNav = !(
        selectedTab == MainTab.LATIHAN &&
            (isRunningEco || uiState.isCountingDown || uiState.isSessionRunning)
        )

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(DeepMidnight)
    ) {
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
        ) {
            when (selectedTab) {
                MainTab.LATIHAN -> {
                    val needsCameraForMode = uiState.sensorMode == SensorMode.FUSION ||
                        uiState.sensorMode == SensorMode.CAMERA_ONLY
                    if (!hasCameraPermission && needsCameraForMode) {
                        CameraPermissionView(
                            onRequestPermission = { permissionsLauncher.launch(requiredPermissions) }
                        )
                    } else {
                        DynamicRingLiveHud(
                            uiState = uiState,
                            latestPoseFlow = viewModel.latestPose,
                            isCameraAllowedOnTab = hasCameraPermission && !uiState.isAnalyzingVideo,
                            showBottomNav = showBottomNav,
                        onPoseFrame = viewModel::onPoseFrame,
                        onOpticalRopeEnergy = viewModel::updateLiveOpticalRopeEnergy,
                        onToggleSession = viewModel::toggleSession,
                        onCancelCountdown = viewModel::cancelPreStartCountdown,
                        onCycleCountdown = {
                            val next = when (uiState.startCountdownDurationSec) {
                                3 -> 5
                                5 -> 8
                                8 -> 0
                                else -> 3
                            }
                            DevBlackBox.logUiTap("cycle_countdown", "${next}s")
                            viewModel.setStartCountdownDuration(next)
                        },
                        onFinishSession = { viewModel.finishAndSaveSession(completedByTarget = false) },
                        onResetSession = viewModel::resetSession,
                        onToggleCamera = viewModel::toggleCamera,
                        onCycleSensorMode = viewModel::cycleSensorMode,
                        onCyclePacemakerMode = viewModel::cyclePacemakerMode,
                        onOpenHeartRateScanner = { DevBlackBox.logUiTap("open_hr_scanner"); viewModel.setHeartRateDialogVisible(true) },
                        onToggleSplitBattle = { DevBlackBox.logUiTap("toggle_battle_arena"); viewModel.toggleBattleArena() },
                        onToggleEcoMode = viewModel::toggleEcoMode,
                        onToggleControls = viewModel::toggleControlsVisibility,
                        onOpenModeSheet = { DevBlackBox.logUiTap("open_mode_sheet"); viewModel.setShowModeSheet(true) },
                        onOpenSettings = {
                            DevBlackBox.logUiTap("open_settings", "ATHLETE")
                            settingsInitialCategory = SettingsCategory.ATHLETE
                            showSettingsSheet = true
                        },
                        onOpenLabs = {
                            DevBlackBox.logUiTap("open_settings", "LABS")
                            settingsInitialCategory = SettingsCategory.LABS
                            showSettingsSheet = true
                        },
                        onOpenLiveLog = { DevBlackBox.logUiTap("open_live_log"); showLiveLogDialog = true },
                        onCycleBattleMode = viewModel::cycleBattleArenaMode,
                            onResetBattle = viewModel::resetBattleArena,
                            onCloseBattle = { viewModel.toggleBattleArena() }
                        )
                    }
                }

                MainTab.VIDEO -> {
                    VideoAnalyzerScreen(
                        isAnalyzing = uiState.isAnalyzingVideo,
                        isShuffleMode = uiState.isVideoShuffleMode,
                        onToggleShuffleMode = viewModel::toggleVideoShuffleMode,
                        studioMode = uiState.videoStudioMode,
                        onSelectStudioMode = viewModel::setVideoStudioMode,
                        precisionTier = uiState.studioPrecisionTier,
                        onTogglePrecisionTier = viewModel::toggleStudioPrecisionTier,
                        onCancelAnalysis = viewModel::cancelVideoAnalysis,
                        onShareDebugLogs = { viewModel.shareVideoDebugLogs(context) },
                        onExportActiveLearningFix = { centerMs, label, consented ->
                            viewModel.exportActiveLearningFix(context, centerMs, label, consented)
                        },
                        selectedSkeletonStyle = uiState.selectedSkeletonStyle,
                        onSelectSkeletonStyle = viewModel::setSkeletonStyle,
                        selectedSignatureGender = uiState.selectedSignatureGender,
                        onSelectSignatureGender = viewModel::setSignatureGender,
                        poseRenderMode = uiState.studioPoseRenderMode,
                        onSelectPoseRenderMode = viewModel::setStudioPoseRenderMode,
                        progress = uiState.videoProgress,
                        result = uiState.videoResult,
                        errorMessage = uiState.videoError,
                        queueIndex = uiState.videoQueueIndex,
                        queueTotal = uiState.videoQueueTotal,
                        batchResults = uiState.batchCompletedResults,
                        pausePlayback = shareCardTarget != null,
                        onPickVideo = { videoPickerLauncher.launch(arrayOf("video/*")) },
                        onShareResult = { res ->
                            val moveStrMap = LinkedHashMap<String, Int>()
                            for ((m, c) in res.moveCounts) {
                                if (c > 0) moveStrMap[m.label] = c
                            }
                            val session = WorkoutSession(
                                id = "video_share",
                                timestampMillis = System.currentTimeMillis(),
                                modeLabel = when {
                                    uiState.isVideoShuffleMode -> "Video • Shuffle"
                                    else -> "Video"
                                },
                                modeType = when {
                                    uiState.isVideoShuffleMode -> WorkoutModeType.FREESTYLE_SHUFFLE
                                    else -> WorkoutModeType.FREE
                                },
                                jumpCount = res.jumpCount,
                                durationMs = res.durationMs,
                                averageRpm = res.averageRpm,
                                peakRpm = res.peakRpm,
                                estimatedCalories = res.estimatedCalories,
                                bestStreak = res.bestStreak,
                                trips = res.trips,
                                formScore = res.formScore,
                                beatSyncScore = res.beatSyncScore,
                                detectedBpm = res.detectedBpm,
                                comboCount = res.comboCount,
                                ropeTypeLabel = uiState.ropeType.label,
                                moveBreakdown = moveStrMap,
                                avgJumpHeightCm = res.plyometrics.avgJumpHeightCm,
                                avgGctMs = res.plyometrics.avgGctMs,
                                avgRsi = res.plyometrics.reactiveStrengthIndex,
                                sessionSource = SessionSource.VIDEO_STUDIO
                            )
                            shareCardTarget = ShareCardRequest(
                                session = session,
                                backdrop = res.finalPreviewBitmap,
                                styleLabel = res.style.label,
                                sourceVideoUri = res.sourceUri,
                                telemetryEvents = res.telemetryEvents,
                                poseFrames = res.poseFrames,
                                skeletonStyle = uiState.selectedSkeletonStyle,
                                signatureGender = uiState.selectedSignatureGender
                            )
                        },
                        onSaveResultToHistory = { res ->
                            viewModel.saveVideoResultToHistory(res)
                            selectedTab = MainTab.RIWAYAT
                        },
                        onClose = {
                            viewModel.closeVideoSheet()
                            selectedTab = MainTab.LATIHAN
                        }
                    )
                }

                MainTab.RIWAYAT -> {
                    HistoryTabScreen(
                        stats = uiState.cumulativeStats,
                        dailyGoalJumps = uiState.dailyGoalJumps,
                        sessions = uiState.historySessions,
                        onShareSession = { session -> shareCardTarget = ShareCardRequest(session = session) },
                        onDeleteSession = viewModel::deleteHistorySession,
                        onExportHistoryCsv = { viewModel.exportHistoryBackup(context) },
                        onOpenSkillAcademy = { viewModel.setSkillAcademyDialogVisible(true) }
                    )
                }
            }
        }

        if (showBottomNav) {
            TwoToneBottomNavBar(
                selectedTab = selectedTab,
                onSelectTab = { nextTab ->
                    if (nextTab == selectedTab) return@TwoToneBottomNavBar
                    DevBlackBox.logQuick("UI", "tab_switch", "from", selectedTab.name, "to", nextTab.name)
                    if (selectedTab == MainTab.LATIHAN && (uiState.isSessionRunning || uiState.isCountingDown)) {
                        viewModel.pauseSession()
                    }
                    if (nextTab == MainTab.VIDEO) {
                        viewModel.openVideoSheet()
                    } else if (selectedTab == MainTab.VIDEO) {
                        viewModel.leaveVideoTab()
                    }
                    selectedTab = nextTab
                }
            )
        }
    }

    // Mode Selector Sheet (with Freestyle & Custom Inputs)
    if (uiState.showModeSheet) {
        WorkoutModeSheet(
            currentConfig = uiState.workoutConfig,
            onApply = viewModel::updateWorkoutConfig,
            onDismiss = { viewModel.setShowModeSheet(false) }
        )
    }

    // Categorized High-Usability Settings Bottom Sheet (Athlete • AI & Pace • Display • Labs / Advanced)
    if (showSettingsSheet) {
        CategorizedWorkoutSettingsSheet(
            uiState = uiState,
            initialCategory = settingsInitialCategory,
            onCycleSensorMode = viewModel::cycleSensorMode,
            onTogglePocketImu = viewModel::togglePocketImuMode,
            onSelectCountdown = viewModel::setStartCountdownDuration,
            onToggleGestureControl = viewModel::toggleGestureControl,
            onToggleDoubleClap = viewModel::toggleDoubleClapControl,
            onUpdateAthleteProfile = viewModel::updateAthleteProfile,
            onCyclePacemakerMode = viewModel::cyclePacemakerMode,
            onSetPacemakerRpm = viewModel::setPacemakerRpm,
            onSetPacemakerBluetoothOffsetMs = viewModel::setPacemakerBluetoothOffsetMs,
            onOpenHeartRateScanner = {
                showSettingsSheet = false
                viewModel.setHeartRateDialogVisible(true)
            },
            onOpenSkillAcademy = {
                showSettingsSheet = false
                viewModel.setSkillAcademyDialogVisible(true)
            },
            onStartSplitBattle = {
                showSettingsSheet = false
                viewModel.toggleBattleArena()
            },
            onToggleSkeleton = viewModel::toggleSkeletonOverlay,
            onToggleAudio = viewModel::toggleAudio,
            onToggleEcoMode = {
                viewModel.toggleEcoMode()
            },
            onToggleAutoHideControls = viewModel::toggleAutoHideControls,
            onToggleDiagnostics = viewModel::toggleDiagnostics,
            onOpenLiveLog = {
                showSettingsSheet = false
                showLiveLogDialog = true
            },
            onExportDiagnosticLog = {
                viewModel.exportAndShareDiagnosticLog(context)
            },
            onCheckForUpdates = {
                if (uiState.availableUpdate != null) {
                    showSettingsSheet = false
                    viewModel.openUpdateDialog()
                } else {
                    viewModel.checkForUpdates(manual = true)
                }
            },
            onDismiss = { showSettingsSheet = false }
        )
    }

    if (showLiveLogDialog) {
        LiveLogDialog(
            isSessionRunning = uiState.isSessionRunning,
            loggedRowCount = uiState.perfStats.loggedRows,
            loadTailLines = { viewModel.loadLiveDiagnosticTailLines() },
            onShareLogFile = { viewModel.exportAndShareDiagnosticLog(context) },
            onDismiss = { showLiveLogDialog = false }
        )
    }

    if (uiState.showHeartRateDialog) {
        OpticalHeartRateDialog(
            snapshot = uiState.heartRateSnapshot,
            onOpticalSample = { r, g -> viewModel.feedOpticalHrSample(r, g) },
            onDismiss = { viewModel.setHeartRateDialogVisible(false) }
        )
    }

    if (uiState.showSkillAcademyDialog) {
        SkillAcademyDialog(
            skillNodes = uiState.skillNodes,
            adaptivePlan = uiState.adaptivePlan,
            onDismiss = { viewModel.setSkillAcademyDialogVisible(false) }
        )
    }

    // Completed Session Summary Dialog
    uiState.completedSessionSummary?.let { summary ->
        SessionSummaryDialog(
            session = summary,
            onShareSession = { session ->
                shareCardTarget = ShareCardRequest(session = session, styleLabel = uiState.jumpStyle.label)
            },
            onDismiss = viewModel::dismissSummaryDialog
        )
    }

    // Share Card & Live Animated Video Watermark Studio Dialog
    shareCardTarget?.let { req ->
        ShareCardDialog(
            session = req.session,
            backdropBitmap = req.backdrop,
            styleLabel = req.styleLabel,
            sourceVideoUri = req.sourceVideoUri,
            telemetryEvents = req.telemetryEvents,
            poseFrames = req.poseFrames,
            initialSkeletonStyle = req.skeletonStyle,
            initialSignatureGender = req.signatureGender,
            onDismiss = { shareCardTarget = null }
        )
    }

    // In-App GitHub Release Update Dialog
    val pendingUpdate = uiState.availableUpdate
    if (uiState.showUpdateDialog && pendingUpdate != null) {
        AppUpdateDialog(
            release = pendingUpdate,
            onDownloadApk = {
                viewModel.dismissUpdateDialog()
                context.openExternalUrl(pendingUpdate.apkDownloadUrl)
            },
            onOpenReleasePage = {
                viewModel.dismissUpdateDialog()
                context.openExternalUrl(pendingUpdate.releasePageUrl)
            },
            onDismiss = viewModel::dismissUpdateDialog
        )
    }
}

/**
 * Design 3 — Dynamic Ring HUD (Deep Midnight #0D1321 + Ice Mint #2EE59D).
 */
@Composable
private fun DynamicRingLiveHud(
    uiState: JumpRopeUiState,
    latestPoseFlow: StateFlow<PoseFrame?>,
    isCameraAllowedOnTab: Boolean,
    showBottomNav: Boolean = true,
    onPoseFrame: (PoseFrame) -> Unit,
    onOpticalRopeEnergy: (Float, Float) -> Unit = { _, _ -> },
    onToggleSession: () -> Unit,
    onCancelCountdown: () -> Unit,
    onCycleCountdown: () -> Unit,
    onFinishSession: () -> Unit,
    onResetSession: () -> Unit,
    onToggleCamera: () -> Unit,
    onCycleSensorMode: () -> Unit = {},
    onCyclePacemakerMode: () -> Unit = {},
    onOpenHeartRateScanner: () -> Unit = {},
    onToggleSplitBattle: () -> Unit = {},
    onToggleEcoMode: () -> Unit,
    onToggleControls: () -> Unit,
    onOpenModeSheet: () -> Unit,
    onOpenSettings: () -> Unit,
    onOpenLabs: () -> Unit = {},
    onOpenLiveLog: () -> Unit = {},
    onCycleBattleMode: () -> Unit = {},
    onResetBattle: () -> Unit = {},
    onCloseBattle: () -> Unit = {}
) {
    val metrics = uiState.metrics
    val config = uiState.workoutConfig
    val progress = uiState.workoutProgress
    val isRunningEco = uiState.isSessionRunning && uiState.isEcoMode
    val showTopCockpitBar = !uiState.isSessionRunning && !uiState.isCountingDown
    val showPlayControls = (!uiState.isSessionRunning || uiState.isControlsVisible) && !uiState.isCountingDown
    val isPureBlackMode = isRunningEco ||
        uiState.sensorMode == SensorMode.AUDIO_ONLY ||
        uiState.sensorMode == SensorMode.POCKET_IMU

    // Compute intuitive ring progress for ALL 4 modes
    val rawRingProgress = when (config.mode) {
        WorkoutModeType.FREE, WorkoutModeType.FREESTYLE_SHUFFLE -> {
            val interval = config.milestoneInterval.coerceAtLeast(10)
            if (metrics.jumpCount == 0) 0f
            else {
                val mod = metrics.jumpCount % interval
                if (mod == 0) 1f else mod.toFloat() / interval.toFloat()
            }
        }
        else -> safeUnitFraction(progress.progressFraction)
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null
            ) {
                if (uiState.isSessionRunning && !isRunningEco && !uiState.isCountingDown) {
                    onToggleControls()
                }
            }
    ) {
        // 1. Full-bleed Camera Preview
        CameraPreview(
            lensFacing = uiState.lensFacing,
            isCameraActive = uiState.isCameraActive && isCameraAllowedOnTab && !uiState.showHeartRateDialog,
            isPreviewEnabled = !isRunningEco,
            isAirborne = metrics.isAirborne,
            onPoseFrame = onPoseFrame,
            onOpticalRopeEnergy = onOpticalRopeEnergy,
            modifier = Modifier.fillMaxSize()
        )

        // 2. Optional Two-Tone Skeleton Overlay (isolated recomposition scope for max FPS!)
        if (uiState.showSkeletonOverlay && !isPureBlackMode) {
            IsolatedPoseOverlay(
                latestPoseFlow = latestPoseFlow,
                isAirborne = metrics.isAirborne,
                skeletonStyle = uiState.selectedSkeletonStyle,
                signatureGender = uiState.selectedSignatureGender,
                isLiveFrontCamera = uiState.lensFacing == CameraSelector.LENS_FACING_FRONT,
                tripsCount = uiState.tripsCount,
                modifier = Modifier.fillMaxSize()
            )
        }

        // 3. Dedicated Pure AMOLED Eco Mode Overlay (strictly post-Play!)
        if (isRunningEco) {
            EcoModeOverlay(
                uiState = uiState,
                onToggleSession = onToggleSession,
                onFinishSession = onFinishSession,
                onExitEco = onToggleEcoMode
            )
            return@Box
        }

        // 4. Subtle Top & Bottom Deep Midnight Vignette for crisp legibility
        val hudVignetteBrush = remember {
            Brush.verticalGradient(
                0.0f to DeepMidnight.copy(alpha = 0.56f),
                0.28f to Color.Transparent,
                0.68f to Color.Transparent,
                1.0f to DeepMidnight.copy(alpha = 0.72f)
            )
        }
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(hudVignetteBrush)
        )

        // 5. Camera-Free Minimalist Backdrop (Audio-Only or Pocket IMU)
        val isCameraSensorActive = uiState.sensorMode != SensorMode.AUDIO_ONLY &&
            uiState.sensorMode != SensorMode.POCKET_IMU
        if (!isCameraSensorActive) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(DeepMidnight)
            )
        }

        // 5b. [UI-03] Soft Orange Screen-Edge Border when feet/body are out of frame
        val isTrackingLost = !uiState.isCountingDown &&
            TrackingLostFeedbackController.isTrackingLost(uiState.framingStatus, isCameraActive = isCameraSensorActive)
        if (isTrackingLost) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .border(BorderStroke(6.dp, Color(0xFFFF9F43).copy(alpha = 0.72f)))
            )
        }

        // 6. Clean HUD Foreground
        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .displayCutoutPadding()
                .padding(horizontal = 20.dp, vertical = 14.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            // TOP BAR: Visible in IDLE / PAUSED; collapses during active RUNNING_MINIMAL play!
            AnimatedVisibility(
                visible = showTopCockpitBar,
                enter = fadeIn(),
                exit = fadeOut()
            ) {
                val haptics = LocalHapticFeedback.current
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Surface(
                        onClick = onOpenModeSheet,
                        shape = CircleShape,
                        color = DeepMidnight.copy(alpha = 0.56f),
                        border = BorderStroke(1.dp, MidnightBorder),
                        modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 13.dp, vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(8.dp)
                                    .clip(CircleShape)
                                    .background(IceMint)
                            )
                            Spacer(Modifier.width(7.dp))
                            Text(
                                text = config.shortLabel(),
                                color = TextPrimary,
                                fontSize = 13.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Spacer(Modifier.width(3.dp))
                            Icon(
                                imageVector = Icons.Rounded.KeyboardArrowDown,
                                contentDescription = "Select Mode",
                                tint = TextSecondary,
                                modifier = Modifier.size(17.dp)
                            )
                        }
                    }

                    Row(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        // v7.0 1-Tap Sensor Mode Pill (Fusion AI / Pocket IMU / Audio Eco / Camera)
                        Surface(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onCycleSensorMode()
                            },
                            shape = CircleShape,
                            color = if (uiState.sensorMode == SensorMode.POCKET_IMU || uiState.sensorMode == SensorMode.AUDIO_ONLY) {
                                IceMintSoft
                            } else {
                                DeepMidnight.copy(alpha = 0.56f)
                            },
                            border = BorderStroke(1.dp, IceMint.copy(alpha = 0.55f)),
                            modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 11.dp, vertical = 10.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(5.dp)
                            ) {
                                Icon(
                                    imageVector = when (uiState.sensorMode) {
                                        SensorMode.FUSION -> Icons.Rounded.Videocam
                                        SensorMode.POCKET_IMU -> Icons.Rounded.FitnessCenter
                                        SensorMode.AUDIO_ONLY -> Icons.Rounded.GraphicEq
                                        SensorMode.CAMERA_ONLY -> Icons.Rounded.Videocam
                                    },
                                    contentDescription = "Cycle Sensor Mode",
                                    tint = IceMint,
                                    modifier = Modifier.size(15.dp)
                                )
                                Text(
                                    text = uiState.sensorMode.label,
                                    color = IceMint,
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 1
                                )
                            }
                        }

                        Box {
                            CircularHudIconButton(
                                icon = Icons.Rounded.Settings,
                                contentDescription = "Settings",
                                onClick = onOpenSettings
                            )
                            if (uiState.availableUpdate != null) {
                                Box(
                                    modifier = Modifier
                                        .align(Alignment.TopEnd)
                                        .offset(x = (-2).dp, y = 2.dp)
                                        .size(10.dp)
                                        .clip(CircleShape)
                                        .background(IceMint)
                                )
                            }
                        }
                        if (uiState.sensorMode != SensorMode.AUDIO_ONLY && uiState.sensorMode != SensorMode.POCKET_IMU) {
                            CircularHudIconButton(
                                icon = Icons.Rounded.Cameraswitch,
                                contentDescription = "Switch Camera",
                                onClick = onToggleCamera
                            )
                        }
                    }
                }
            }

            // Thermal Warning Badge during Active Play (when WARM or HOT)
            if (uiState.isSessionRunning && uiState.thermalTier != ThermalTier.COOL) {
                val tint = if (uiState.thermalTier == ThermalTier.HOT) Color(0xFFFB7185) else Color(0xFFFFB020)
                Surface(
                    shape = CircleShape,
                    color = DeepMidnight.copy(alpha = 0.64f),
                    border = BorderStroke(1.dp, tint.copy(alpha = 0.65f))
                ) {
                    Text(
                        text = "Thermal: ${if (uiState.thermalTier == ThermalTier.HOT) "Hot" else "Warm"}",
                        color = tint,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp)
                    )
                }
            }

            // 2-Player Split-Screen Battle Scoreboard (when active)
            if (uiState.battleState.isActive || uiState.battleState.winnerLabel != null) {
                Spacer(Modifier.height(8.dp))
                SplitBattleArenaBanner(
                    battleState = uiState.battleState,
                    onCycleMode = onCycleBattleMode,
                    onResetBattle = onResetBattle,
                    onCloseBattle = onCloseBattle
                )
            }

            // Optional Live AI Performance Monitor Pill (tap to open full virtualized LiveLogDialog!)
            if (uiState.isDiagnosticsEnabled && !uiState.isCountingDown) {
                Spacer(Modifier.height(8.dp))
                val p = uiState.perfStats
                val aiMsStr = String.format(Locale.US, "%.2fms", p.aiProcessUs / 1000.0)
                Surface(
                    onClick = onOpenLiveLog,
                    shape = CircleShape,
                    color = DeepMidnight.copy(alpha = 0.58f),
                    border = BorderStroke(1.dp, IceMint.copy(alpha = 0.45f)),
                    modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                ) {
                    Box(
                        contentAlignment = Alignment.Center,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp)
                    ) {
                        Text(
                            text = "${p.liveFps} FPS • AI $aiMsStr • ${p.usedHeapMb}MB • LOG ${p.loggedRows}",
                            color = IceMint,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Bold,
                            style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
                        )
                    }
                }
            }

            // Pocket IMU Camera-Free Cockpit Badge
            if (uiState.sensorMode == SensorMode.POCKET_IMU && !uiState.isCountingDown) {
                Spacer(Modifier.height(8.dp))
                Surface(
                    shape = CircleShape,
                    color = DeepMidnight.copy(alpha = 0.64f),
                    border = BorderStroke(1.dp, IceMint.copy(alpha = 0.55f))
                ) {
                    Text(
                        text = if (uiState.isSessionRunning) {
                            "POCKET IMU ACTIVE • 100 Hz Gyro-Gravity Locked"
                        } else {
                            "Pocket IMU Ready • Press Play & slide phone into pocket"
                        },
                        color = IceMint,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(horizontal = 13.dp, vertical = 5.dp)
                    )
                }
            }

            // Smart Camera Framing Assistant & Touchless Hand-Gesture Hold Indicator
            if (uiState.sensorMode != SensorMode.AUDIO_ONLY && uiState.sensorMode != SensorMode.POCKET_IMU && !uiState.isCountingDown) {
                if (uiState.gestureHoldProgress > 0.02f) {
                    Spacer(Modifier.height(10.dp))
                    Surface(
                        shape = RoundedCornerShape(16.dp),
                        color = DeepMidnight.copy(alpha = 0.72f),
                        border = BorderStroke(1.dp, IceMint)
                    ) {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth(0.76f)
                                .padding(horizontal = 14.dp, vertical = 8.dp),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text(
                                text = if (uiState.isSessionRunning) "HOLD HAND UP TO PAUSE..." else "HOLD HAND UP TO START...",
                                color = IceMint,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.ExtraBold,
                                letterSpacing = 1.sp
                            )
                            Spacer(Modifier.height(6.dp))
                            LinearProgressIndicator(
                                progress = { safeUnitFraction(uiState.gestureHoldProgress) },
                                color = IceMint,
                                trackColor = MidnightElevated,
                                strokeCap = StrokeCap.Round,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(5.dp)
                            )
                        }
                    }
                } else if (!uiState.isSessionRunning) {
                    val framing = uiState.framingStatus
                    val hintText = when {
                        framing == FramingStatus.READY && uiState.isGestureControlEnabled ->
                            "Full body locked • Raise 1 hand to start"
                        framing == FramingStatus.READY ->
                            "Full body locked • Ready to jump"
                        else -> framing.guidance
                    }
                    Spacer(Modifier.height(8.dp))
                    Surface(
                        shape = CircleShape,
                        color = DeepMidnight.copy(alpha = 0.56f),
                        border = BorderStroke(
                            1.dp,
                            if (framing.isOptimal) IceMint.copy(alpha = 0.5f) else MidnightBorder
                        )
                    ) {
                        Text(
                            text = hintText,
                            color = if (framing.isOptimal) IceMint else TextPrimary.copy(alpha = 0.85f),
                            fontSize = 11.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(horizontal = 13.dp, vertical = 5.dp)
                        )
                    }
                }
            }

            Spacer(Modifier.weight(0.55f))

            // UPPER-CENTER: Glowing Dynamic Circular Progress Ring + Giant Jump/Move Counter
            val isShuffleMode = config.mode == WorkoutModeType.FREESTYLE_SHUFFLE
            val isCameraSensor = uiState.sensorMode != SensorMode.AUDIO_ONLY && uiState.sensorMode != SensorMode.POCKET_IMU
            val ringSubLabel = when {
                config.mode == WorkoutModeType.HIIT && uiState.isSessionRunning -> {
                    val phaseTxt = if (progress.hiitPhase == HiitPhase.WORK) "WORK" else "REST"
                    "$phaseTxt • R${progress.currentRound}/${progress.totalRounds}"
                }
                uiState.sensorMode == SensorMode.POCKET_IMU && !uiState.isSessionRunning -> "POCKET IMU"
                metrics.detectorStatus == DetectorStatus.NO_PERSON && isCameraSensor ->
                    "STEP INTO FRAME"
                metrics.detectorStatus == DetectorStatus.CALIBRATING && isCameraSensor -> "CALIBRATING..."
                isShuffleMode -> "MOVES"
                else -> "JUMPS"
            }

            DynamicProgressRingCounter(
                jumpCount = metrics.jumpCount,
                targetProgress = rawRingProgress,
                subLabel = ringSubLabel,
                isAirborne = metrics.isAirborne
            )

            // Clean Two-Tone Live AI Trick, Form Coach & Beat-Sync Pill (visible once moving)
            if (uiState.isSessionRunning && (metrics.jumpCount > 0 || uiState.beatSync.detectedBpm > 0)) {
                Spacer(Modifier.height(12.dp))
                val formScore = uiState.formCoach.overallScore
                val bpm = uiState.beatSync.detectedBpm
                val syncScore = uiState.beatSync.beatSyncScore
                val badgeText = buildString {
                    append(uiState.currentMove.label.uppercase(Locale.US))
                    if (formScore > 0) append("  •  FORM $formScore%")
                    if (bpm > 0) {
                        append("  •  $bpm BPM")
                        if (syncScore > 0) append(" ($syncScore%)")
                    }
                }
                Surface(
                    shape = CircleShape,
                    color = DeepMidnight.copy(alpha = 0.56f),
                    border = BorderStroke(1.dp, IceMint.copy(alpha = 0.4f))
                ) {
                    Text(
                        text = badgeText,
                        color = IceMint,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 1.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp)
                    )
                }

                // Live Plyometrics Force-Plate Strip
                val plyo = uiState.plyometrics
                val showPlyo = plyo.avgJumpHeightCm > 0.2f && plyo.avgGctMs > 0
                if (showPlyo) {
                    Spacer(Modifier.height(6.dp))
                    val plyoLine = if (plyo.lrSymmetryPct > 0) {
                        String.format(
                            Locale.US,
                            "%.1fcm • %dms GCT • RSI %.2f • L/R %d%%",
                            plyo.avgJumpHeightCm,
                            plyo.avgGctMs,
                            plyo.reactiveStrengthIndex,
                            plyo.lrSymmetryPct
                        )
                    } else {
                        String.format(
                            Locale.US,
                            "%.1fcm • %dms GCT • RSI %.2f",
                            plyo.avgJumpHeightCm,
                            plyo.avgGctMs,
                            plyo.reactiveStrengthIndex
                        )
                    }
                    Text(
                        text = plyoLine,
                        color = IceMint,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.SemiBold,
                        style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum"),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }

            }

            // [UI-16] 2.5m Glanceable Live Coaching Banner (16.sp bold AMOLED pill, zero overlap with counter or controls)
            val liveCoachingCue = resolveLiveCoachingCue(uiState)
            LiveCoachingBanner(
                visible = uiState.isSessionRunning && !uiState.isCountingDown && liveCoachingCue != null,
                cue = liveCoachingCue,
                modifier = Modifier.padding(top = 12.dp)
            )

            Spacer(Modifier.weight(1f))

            // [UI-06] Core-First Pre-Workout Quick Dock: Pace + Labs / Advanced (rPPG, 2P Battle, Pocket IMU moved to Labs)
            AnimatedVisibility(
                visible = !uiState.isSessionRunning && showPlayControls,
                enter = fadeIn(),
                exit = fadeOut()
            ) {
                val haptics = LocalHapticFeedback.current
                val paceActive = uiState.pacemakerMode != PacemakerMode.OFF && uiState.pacemakerRpm > 0
                val labsActive = uiState.battleState.isActive || uiState.sensorMode == SensorMode.POCKET_IMU
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(bottom = 10.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    QuickDockChip(
                        title = "Pace",
                        value = if (paceActive) "${uiState.pacemakerRpm} SPM" else "Off",
                        active = paceActive,
                        onClick = {
                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            onCyclePacemakerMode()
                        },
                        modifier = Modifier.weight(1f)
                    )
                    QuickDockChip(
                        title = "Labs",
                        value = if (labsActive) "Active" else "Advanced",
                        active = labsActive,
                        onClick = {
                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            onOpenLabs()
                        },
                        modifier = Modifier.weight(1f)
                    )
                }
            }

            // LOWER SYMMETRICAL STAT STRIP (semi-transparent so athlete & feet remain visible)
            val timerMs = when (config.mode) {
                WorkoutModeType.TARGET_TIME,
                WorkoutModeType.HIIT -> progress.remainingMs ?: metrics.elapsedMs
                else -> metrics.elapsedMs
            }

            Surface(
                shape = RoundedCornerShape(24.dp),
                color = DeepMidnight.copy(alpha = 0.56f),
                border = BorderStroke(1.dp, MidnightBorder.copy(alpha = 0.65f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 22.dp, vertical = 16.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(
                            text = "${metrics.currentRpm}",
                            color = TextPrimary,
                            fontSize = 22.sp,
                            fontWeight = FontWeight.Bold,
                            style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
                        )
                        Text(
                            text = "RPM",
                            color = TextSecondary,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Medium
                        )
                    }

                    Text(
                        text = formatElapsedTimer(timerMs),
                        color = TextPrimary,
                        fontSize = 28.sp,
                        fontWeight = FontWeight.Bold,
                        style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
                    )

                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(
                            text = String.format(Locale.US, "%.0f", metrics.estimatedCalories),
                            color = TextPrimary,
                            fontSize = 22.sp,
                            fontWeight = FontWeight.Bold,
                            style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
                        )
                        Text(
                            text = "kcal",
                            color = TextSecondary,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Medium
                        )
                    }
                }
            }

            Spacer(Modifier.height(18.dp))

            // CIRCULAR PRIMARY PLAY/PAUSE BUTTON + SECONDARY COUNTDOWN / RESET & STOP BUTTONS
            AnimatedVisibility(
                visible = showPlayControls,
                enter = fadeIn(),
                exit = fadeOut()
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .then(if (!showBottomNav) Modifier.navigationBarsPadding() else Modifier)
                        .padding(bottom = 6.dp),
                    horizontalArrangement = Arrangement.Center,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    // Left slot: Reset (when paused with progress) OR quick 3s/5s/8s Countdown pill (when idle)
                    Box(
                        modifier = Modifier.defaultMinSize(minWidth = 72.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        if (!uiState.isSessionRunning && uiState.hasActiveProgress) {
                            CircularHudIconButton(
                                icon = Icons.Rounded.Refresh,
                                contentDescription = "Reset",
                                onClick = onResetSession,
                                sizeDp = 48
                            )
                        } else if (!uiState.isSessionRunning) {
                            Surface(
                                onClick = onCycleCountdown,
                                shape = CircleShape,
                                color = MidnightGlass,
                                border = BorderStroke(
                                    1.dp,
                                    if (uiState.startCountdownDurationSec > 0) IceMint.copy(alpha = 0.5f) else MidnightBorder
                                ),
                                modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 11.dp, vertical = 10.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.Timer,
                                        contentDescription = "Start Countdown",
                                        tint = if (uiState.startCountdownDurationSec > 0) IceMint else TextSecondary,
                                        modifier = Modifier.size(16.dp)
                                    )
                                    Text(
                                        text = if (uiState.startCountdownDurationSec > 0) {
                                            "${uiState.startCountdownDurationSec}s"
                                        } else {
                                            "Off"
                                        },
                                        color = if (uiState.startCountdownDurationSec > 0) TextPrimary else TextSecondary,
                                        fontSize = 13.sp,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1
                                    )
                                }
                            }
                        }
                    }

                    Spacer(Modifier.width(16.dp))

                    // Center: Prominent Circular Ice Mint Play / Pause Button
                    Surface(
                        onClick = onToggleSession,
                        shape = CircleShape,
                        color = IceMint,
                        shadowElevation = 10.dp,
                        modifier = Modifier.size(72.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = if (uiState.isSessionRunning) {
                                    Icons.Rounded.Pause
                                } else {
                                    Icons.Rounded.PlayArrow
                                },
                                contentDescription = if (uiState.isSessionRunning) "Pause" else "Start",
                                tint = DeepMidnight,
                                modifier = Modifier.size(36.dp)
                            )
                        }
                    }

                    Spacer(Modifier.width(16.dp))

                    // Right slot: Stop / Finish (visible when active progress exists)
                    Box(
                        modifier = Modifier.width(72.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        if (uiState.hasActiveProgress) {
                            CircularHudIconButton(
                                icon = Icons.Rounded.Stop,
                                contentDescription = "Finish",
                                onClick = onFinishSession,
                                sizeDp = 48
                            )
                        }
                    }
                }
            }

            // Subtle hint when controls & toolbar are hidden during active session
            if (uiState.isSessionRunning && !uiState.isControlsVisible && !uiState.isCountingDown) {
                Text(
                    text = "Tap screen to show toolbar",
                    color = TextPrimary.copy(alpha = 0.82f),
                    fontSize = 12.sp,
                    modifier = Modifier
                        .then(if (!showBottomNav) Modifier.navigationBarsPadding() else Modifier)
                        .padding(bottom = 8.dp)
                )
            }
        }

        // 7. Full-Screen Pre-Start Countdown Overlay (3s / 5s / 8s after pressing Play)
        if (uiState.isCountingDown) {
            PreStartCountdownOverlay(
                remainingSeconds = uiState.preStartCountdownRemaining,
                totalSeconds = uiState.startCountdownDurationSec.coerceAtLeast(1),
                onCancel = onCancelCountdown
            )
        }
    }
}

internal fun safeUnitFraction(value: Float): Float =
    if (value.isFinite()) value.coerceIn(0f, 1f) else 0f

@Composable
private fun DynamicProgressRingCounter(
    jumpCount: Int,
    targetProgress: Float,
    subLabel: String,
    isAirborne: Boolean
) {
    val progress by animateFloatAsState(
        targetValue = safeUnitFraction(targetProgress),
        animationSpec = tween(durationMillis = 320, easing = FastOutSlowInEasing),
        label = "ringProgress"
    )
    val scaleFactor by animateFloatAsState(
        targetValue = if (isAirborne) 1.06f else 1f,
        animationSpec = spring(
            dampingRatio = Spring.DampingRatioMediumBouncy,
            stiffness = Spring.StiffnessMedium
        ),
        label = "ringCountBounce"
    )
    val density = LocalDensity.current
    val strokePx = remember(density) { with(density) { 7.5.dp.toPx() } }
    val glowStrokePx = remember(density) { with(density) { 18.dp.toPx() } }
    val ringStroke = remember(strokePx) { Stroke(width = strokePx, cap = StrokeCap.Round) }
    val haloStroke = remember(glowStrokePx) { Stroke(width = glowStrokePx * 0.72f, cap = StrokeCap.Round) }
    val groundedAmbientBrush = remember(density) {
        val boxPx = with(density) { 236.dp.toPx() }
        Brush.radialGradient(
            colors = listOf(IceMint.copy(alpha = 0.12f), Color.Transparent),
            center = Offset(boxPx * 0.5f, boxPx * 0.5f),
            radius = boxPx * 0.56f
        )
    }
    val airborneAmbientBrush = remember(density) {
        val boxPx = with(density) { 236.dp.toPx() }
        Brush.radialGradient(
            colors = listOf(IceMint.copy(alpha = 0.22f), Color.Transparent),
            center = Offset(boxPx * 0.5f, boxPx * 0.5f),
            radius = boxPx * 0.56f
        )
    }
    val ambientBrush = if (isAirborne) airborneAmbientBrush else groundedAmbientBrush

    Box(
        modifier = Modifier.size(236.dp),
        contentAlignment = Alignment.Center
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val inset = glowStrokePx / 2f
            val arcSize = Size(size.width - glowStrokePx, size.height - glowStrokePx)
            val topLeft = Offset(inset, inset)

            // Soft radial ambient glow behind the ring
            drawCircle(brush = ambientBrush)

            // Subtle dark track ring
            drawArc(
                color = Color.White.copy(alpha = 0.14f),
                startAngle = -90f,
                sweepAngle = 360f,
                useCenter = false,
                topLeft = topLeft,
                size = arcSize,
                style = ringStroke
            )

            val sweep = (safeUnitFraction(progress) * 360f).coerceAtLeast(if (jumpCount > 0) 6f else 0f)
            if (sweep > 0f) {
                // Soft Ice Mint outer halo on active arc
                drawArc(
                    color = IceMintGlow,
                    startAngle = -90f,
                    sweepAngle = sweep,
                    useCenter = false,
                    topLeft = topLeft,
                    size = arcSize,
                    style = haloStroke
                )
                // Crisp Ice Mint progress arc
                drawArc(
                    color = IceMint,
                    startAngle = -90f,
                    sweepAngle = sweep,
                    useCenter = false,
                    topLeft = topLeft,
                    size = arcSize,
                    style = ringStroke
                )

                // Leading bright tip dot
                val angleRad = ((-90f + sweep) * PI / 180.0)
                val radius = arcSize.width / 2f
                val tipX = center.x + (radius * cos(angleRad)).toFloat()
                val tipY = center.y + (radius * sin(angleRad)).toFloat()
                drawCircle(
                    color = Color.White,
                    radius = strokePx * 0.42f,
                    center = Offset(tipX, tipY)
                )
            }
        }

        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            modifier = Modifier.scale(scaleFactor)
        ) {
            Text(
                text = "$jumpCount",
                color = TextPrimary,
                fontSize = 72.sp,
                fontWeight = FontWeight.ExtraBold,
                letterSpacing = (-2).sp,
                style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
            )
            Text(
                text = subLabel,
                color = if (subLabel.startsWith("WORK") || subLabel.startsWith("REST")) {
                    IceMint
                } else {
                    TextPrimary.copy(alpha = 0.78f)
                },
                fontSize = 12.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 1.6.sp
            )
        }
    }
}

private fun resolveLiveCoachingCue(uiState: JumpRopeUiState): LiveCoachingCue? {
    val trip = uiState.tripAutopsy
    if (trip != null) {
        val msg = when {
            trip.headline.isNotBlank() && trip.coachingFix.isNotBlank() ->
                "${trip.headline} - ${trip.coachingFix}"
            trip.headline.isNotBlank() -> trip.headline
            trip.coachingFix.isNotBlank() -> trip.coachingFix
            else -> "Trip detected - reset rhythm"
        }
        return LiveCoachingCue(message = msg, isWarning = true)
    }

    val plyo = uiState.plyometrics
    if (plyo.avgGctMs > 0 && plyo.bilateralAsymmetryIndexPct >= 15f) {
        val sideHint = if (plyo.dominantSide.isNotBlank() && plyo.dominantSide != "Balanced") {
            "Balance ${plyo.dominantSide} load (${plyo.lrSymmetryPct}% symmetry)"
        } else {
            "Balance L/R landing (${plyo.lrSymmetryPct}% symmetry)"
        }
        return LiveCoachingCue(message = sideHint, isWarning = true)
    }

    val coach = uiState.formCoach
    val tip = coach.coachingTip.trim()
    val hasActionableTip = tip.isNotEmpty() && tip != "Start moving for live AI Form Coach"
    if (coach.overallScore in 1..79 && hasActionableTip) {
        return LiveCoachingCue(message = tip, isWarning = true)
    }
    if (coach.overallScore >= 80 && coach.sampleCount > 0 && hasActionableTip) {
        return LiveCoachingCue(message = tip, isWarning = false)
    }
    return null
}

@Composable
private fun LiveCoachingBanner(
    visible: Boolean,
    cue: LiveCoachingCue?,
    modifier: Modifier = Modifier
) {
    val lastCue = remember { mutableStateOf<LiveCoachingCue?>(null) }
    SideEffect {
        if (cue != null) {
            lastCue.value = cue
        }
    }
    val displayCue = cue ?: lastCue.value

    AnimatedVisibility(
        visible = visible && displayCue != null,
        enter = fadeIn(animationSpec = tween(durationMillis = 220)) +
            slideInVertically(animationSpec = tween(durationMillis = 220)) { it / 3 },
        exit = fadeOut(animationSpec = tween(durationMillis = 180)) +
            slideOutVertically(animationSpec = tween(durationMillis = 180)) { it / 3 },
        modifier = modifier
    ) {
        if (displayCue != null) {
            val accent = if (displayCue.isWarning) CoachingAmber else IceMint
            Surface(
                shape = RoundedCornerShape(24.dp),
                color = DeepMidnight.copy(alpha = 0.92f),
                border = BorderStroke(1.5.dp, accent.copy(alpha = 0.85f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Icon(
                        imageVector = if (displayCue.isWarning) Icons.Rounded.Warning else Icons.Rounded.CheckCircle,
                        contentDescription = if (displayCue.isWarning) "Form warning" else "Coaching cue",
                        tint = accent,
                        modifier = Modifier.size(22.dp)
                    )
                    Text(
                        text = displayCue.message,
                        color = accent,
                        fontSize = 16.sp,
                        fontWeight = FontWeight.Bold,
                        lineHeight = 20.sp,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }
    }
}

@Composable
private fun QuickDockChip(
    title: String,
    value: String,
    active: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        onClick = onClick,
        shape = RoundedCornerShape(16.dp),
        color = if (active) IceMintSoft else MidnightGlass,
        border = BorderStroke(1.dp, if (active) IceMint.copy(alpha = 0.7f) else MidnightBorder),
        modifier = modifier.defaultMinSize(minHeight = 52.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 6.dp, vertical = 7.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            Text(
                text = title,
                color = if (active) IceMint else TextSecondary,
                fontSize = 12.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = value,
                color = if (active) IceMint else TextPrimary,
                fontSize = 12.sp,
                fontWeight = FontWeight.ExtraBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
            )
        }
    }
}

@Composable
private fun CircularHudIconButton(
    icon: ImageVector,
    contentDescription: String,
    onClick: () -> Unit,
    sizeDp: Int = 48
) {
    Surface(
        onClick = onClick,
        shape = CircleShape,
        color = MidnightGlass,
        border = BorderStroke(1.dp, MidnightBorder),
        modifier = Modifier.size(sizeDp.dp)
    ) {
        Box(contentAlignment = Alignment.Center) {
            Icon(
                imageVector = icon,
                contentDescription = contentDescription,
                tint = TextPrimary,
                modifier = Modifier.size(20.dp)
            )
        }
    }
}

@Composable
private fun TwoToneBottomNavBar(
    selectedTab: MainTab,
    onSelectTab: (MainTab) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(DeepMidnight)
            .navigationBarsPadding()
    ) {
        HorizontalDivider(color = MidnightBorder, thickness = 1.dp)
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(64.dp),
            horizontalArrangement = Arrangement.SpaceEvenly,
            verticalAlignment = Alignment.CenterVertically
        ) {
            MainTab.entries.forEach { tab ->
                val isSelected = tab == selectedTab
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxSize()
                        .clickable(
                            interactionSource = remember { MutableInteractionSource() },
                            indication = null
                        ) { onSelectTab(tab) },
                    contentAlignment = Alignment.Center
                ) {
                    if (isSelected) {
                        Box(
                            modifier = Modifier
                                .align(Alignment.TopCenter)
                                .width(40.dp)
                                .height(3.dp)
                                .clip(RoundedCornerShape(bottomStart = 3.dp, bottomEnd = 3.dp))
                                .background(IceMint)
                        )
                    }
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.Center
                    ) {
                        Icon(
                            imageVector = tab.icon,
                            contentDescription = tab.label,
                            tint = if (isSelected) IceMint else TextSecondary,
                            modifier = Modifier.size(22.dp)
                        )
                        Spacer(Modifier.height(3.dp))
                        Text(
                            text = tab.label,
                            color = if (isSelected) IceMint else TextSecondary,
                            fontSize = 11.sp,
                            fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Medium
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun IsolatedPoseOverlay(
    latestPoseFlow: StateFlow<PoseFrame?>,
    isAirborne: Boolean,
    skeletonStyle: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME,
    signatureGender: SignatureGender = SignatureGender.AUTO,
    isLiveFrontCamera: Boolean = true,
    tripsCount: Int = 0,
    modifier: Modifier = Modifier
) {
    val latestPose by latestPoseFlow.collectAsStateWithLifecycle()
    var isTripAlertActive by remember { mutableStateOf(false) }
    LaunchedEffect(tripsCount) {
        if (tripsCount > 0) {
            isTripAlertActive = true
            delay(1_200L)
            isTripAlertActive = false
        } else {
            isTripAlertActive = false
        }
    }
    PoseOverlay(
        poseFrame = latestPose,
        isAirborne = isAirborne,
        fitCenter = false, // Must match CameraPreview ScaleType.FILL_CENTER
        skeletonStyle = skeletonStyle,
        signatureGender = signatureGender,
        isLiveFrontCamera = isLiveFrontCamera,
        isAsymmetryOrTripAlert = isTripAlertActive,
        modifier = modifier
    )
}

@Composable
private fun EcoModeOverlay(
    uiState: JumpRopeUiState,
    onToggleSession: () -> Unit,
    onFinishSession: () -> Unit,
    onExitEco: () -> Unit
) {
    var isEcoAwake by remember { mutableStateOf(false) }

    LaunchedEffect(isEcoAwake) {
        if (isEcoAwake) {
            delay(4_000L)
            isEcoAwake = false
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.Black)
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null
            ) {
                isEcoAwake = !isEcoAwake
            },
        contentAlignment = Alignment.Center
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            modifier = Modifier.padding(32.dp)
        ) {
            Text(
                text = "AMOLED ECO MODE",
                color = IceMint.copy(alpha = 0.72f),
                fontSize = 11.sp,
                fontWeight = FontWeight.Bold,
                letterSpacing = 2.sp
            )
            if (uiState.thermalTier != ThermalTier.COOL) {
                Spacer(Modifier.height(8.dp))
                val tint = if (uiState.thermalTier == ThermalTier.HOT) Color(0xFFFB7185) else Color(0xFFFFB020)
                Text(
                    text = "Thermal: ${if (uiState.thermalTier == ThermalTier.HOT) "Hot" else "Warm"}",
                    color = tint,
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.Bold
                )
            }
            Spacer(Modifier.height(14.dp))
            Text(
                text = "${uiState.metrics.jumpCount}",
                color = IceMint.copy(alpha = 0.78f),
                fontSize = 84.sp,
                fontWeight = FontWeight.ExtraBold,
                style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
            )
            Spacer(Modifier.height(8.dp))
            Text(
                text = "${uiState.metrics.currentRpm} RPM  •  ${formatElapsedTimer(uiState.metrics.elapsedMs)}",
                color = TextSecondary.copy(alpha = 0.75f),
                fontSize = 15.sp,
                style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
            )
            Spacer(Modifier.height(34.dp))
            AnimatedVisibility(visible = isEcoAwake, enter = fadeIn(), exit = fadeOut()) {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(18.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Surface(
                        onClick = onToggleSession,
                        shape = CircleShape,
                        color = MidnightSurface,
                        border = BorderStroke(1.dp, IceMint.copy(alpha = 0.55f)),
                        modifier = Modifier.size(60.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = if (uiState.isSessionRunning) Icons.Rounded.Pause else Icons.Rounded.PlayArrow,
                                contentDescription = if (uiState.isSessionRunning) "Pause" else "Resume",
                                tint = IceMint,
                                modifier = Modifier.size(28.dp)
                            )
                        }
                    }
                    Surface(
                        onClick = onFinishSession,
                        shape = CircleShape,
                        color = MidnightSurface,
                        border = BorderStroke(1.dp, Color(0xFFFB7185).copy(alpha = 0.65f)),
                        modifier = Modifier.size(60.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = Icons.Rounded.Stop,
                                contentDescription = "Stop",
                                tint = Color(0xFFFB7185),
                                modifier = Modifier.size(26.dp)
                            )
                        }
                    }
                    Surface(
                        onClick = onExitEco,
                        shape = RoundedCornerShape(16.dp),
                        color = MidnightSurface,
                        border = BorderStroke(1.dp, MidnightBorder),
                        modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                    ) {
                        Box(
                            contentAlignment = Alignment.Center,
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp)
                        ) {
                            Text(
                                text = "Exit Eco",
                                color = TextPrimary,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.Bold
                            )
                        }
                    }
                }
            }
            Spacer(Modifier.height(22.dp))
            Text(
                text = if (isEcoAwake) "Controls auto-hide in 4s" else "Tap screen to reveal controls",
                color = TextSecondary.copy(alpha = 0.82f),
                fontSize = 12.sp
            )
        }
    }
}

@Composable
private fun CameraPermissionView(onRequestPermission: () -> Unit) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(DeepMidnight)
            .padding(32.dp),
        contentAlignment = Alignment.Center
    ) {
        Surface(
            shape = RoundedCornerShape(28.dp),
            color = MidnightSurface,
            border = BorderStroke(1.dp, MidnightBorder),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(28.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Surface(
                    shape = CircleShape,
                    color = IceMintSoft,
                    modifier = Modifier.size(68.dp)
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            imageVector = Icons.Rounded.Videocam,
                            contentDescription = null,
                            tint = IceMint,
                            modifier = Modifier.size(34.dp)
                        )
                    }
                }
                Spacer(Modifier.height(20.dp))
                Text(
                    text = "Camera & Microphone Access",
                    color = TextPrimary,
                    fontSize = 22.sp,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center
                )
                Spacer(Modifier.height(10.dp))
                Text(
                    text = "Jumpvex needs camera and microphone access to count your jumps in real time. All AI processing runs 100% on your device.",
                    color = TextSecondary,
                    fontSize = 14.sp,
                    textAlign = TextAlign.Center,
                    lineHeight = 20.sp
                )
                Spacer(Modifier.height(24.dp))
                Button(
                    onClick = onRequestPermission,
                    shape = CircleShape,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = IceMint,
                        contentColor = DeepMidnight
                    ),
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(52.dp)
                ) {
                    Text(
                        text = "Grant Access",
                        fontSize = 15.sp,
                        fontWeight = FontWeight.Bold
                    )
                }
            }
        }
    }
}

@Composable
private fun PreStartCountdownOverlay(
    remainingSeconds: Int,
    totalSeconds: Int,
    onCancel: () -> Unit
) {
    val progress = (remainingSeconds.toFloat() / totalSeconds.coerceAtLeast(1).toFloat()).coerceIn(0f, 1f)
    val animatedSweep by animateFloatAsState(
        targetValue = progress * 360f,
        animationSpec = tween(durationMillis = 350, easing = FastOutSlowInEasing),
        label = "countdownSweep"
    )

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(DeepMidnight.copy(alpha = 0.82f))
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null
            ) { /* absorb clicks while counting down */ },
        contentAlignment = Alignment.Center
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            Text(
                text = "GET READY",
                color = IceMint,
                fontSize = 14.sp,
                fontWeight = FontWeight.Bold,
                letterSpacing = 3.sp
            )
            Spacer(Modifier.height(22.dp))
            val density = LocalDensity.current
            val strokePx = remember(density) { with(density) { 8.dp.toPx() } }
            val glowPx = remember(density) { with(density) { 20.dp.toPx() } }
            val ringStroke = remember(strokePx) { Stroke(width = strokePx, cap = StrokeCap.Round) }
            val haloStroke = remember(glowPx) { Stroke(width = glowPx * 0.72f, cap = StrokeCap.Round) }
            val countdownBrush = remember(density) {
                val boxPx = with(density) { 216.dp.toPx() }
                Brush.radialGradient(
                    colors = listOf(IceMint.copy(alpha = 0.22f), Color.Transparent),
                    center = Offset(boxPx * 0.5f, boxPx * 0.5f),
                    radius = boxPx * 0.56f
                )
            }
            Box(
                modifier = Modifier.size(216.dp),
                contentAlignment = Alignment.Center
            ) {
                Canvas(modifier = Modifier.fillMaxSize()) {
                    val inset = glowPx / 2f
                    val arcSize = Size(size.width - glowPx, size.height - glowPx)
                    val topLeft = Offset(inset, inset)

                    drawCircle(brush = countdownBrush)
                    drawArc(
                        color = Color.White.copy(alpha = 0.14f),
                        startAngle = -90f,
                        sweepAngle = 360f,
                        useCenter = false,
                        topLeft = topLeft,
                        size = arcSize,
                        style = ringStroke
                    )
                    drawArc(
                        color = IceMintGlow,
                        startAngle = -90f,
                        sweepAngle = animatedSweep,
                        useCenter = false,
                        topLeft = topLeft,
                        size = arcSize,
                        style = haloStroke
                    )
                    drawArc(
                        color = IceMint,
                        startAngle = -90f,
                        sweepAngle = animatedSweep,
                        useCenter = false,
                        topLeft = topLeft,
                        size = arcSize,
                        style = ringStroke
                    )
                }

                Text(
                    text = "$remainingSeconds",
                    color = TextPrimary,
                    fontSize = 86.sp,
                    fontWeight = FontWeight.ExtraBold,
                    style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
                )
            }
            Spacer(Modifier.height(18.dp))
            Text(
                text = "Step into camera view",
                color = TextSecondary,
                fontSize = 14.sp
            )
            Spacer(Modifier.height(28.dp))
            OutlinedButton(
                onClick = onCancel,
                shape = CircleShape,
                border = BorderStroke(1.dp, MidnightBorder)
            ) {
                Icon(
                    imageVector = Icons.Rounded.Close,
                    contentDescription = null,
                    tint = TextPrimary,
                    modifier = Modifier.size(18.dp)
                )
                Spacer(Modifier.width(6.dp))
                Text(
                    text = "Cancel",
                    color = TextPrimary,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }
        }
    }
}

@Composable
private fun AppUpdateDialog(
    release: AppReleaseInfo,
    onDownloadApk: () -> Unit,
    onOpenReleasePage: () -> Unit,
    onDismiss: () -> Unit
) {
    Dialog(onDismissRequest = onDismiss) {
        Surface(
            shape = RoundedCornerShape(26.dp),
            color = MidnightSurface,
            border = BorderStroke(1.dp, IceMint.copy(alpha = 0.45f)),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier
                    .verticalScroll(rememberScrollState())
                    .padding(24.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Surface(
                    shape = CircleShape,
                    color = IceMintSoft,
                    modifier = Modifier.size(60.dp)
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            imageVector = Icons.Rounded.SystemUpdate,
                            contentDescription = null,
                            tint = IceMint,
                            modifier = Modifier.size(30.dp)
                        )
                    }
                }
                Spacer(Modifier.height(16.dp))
                Text(
                    text = "Jumpvex v${release.versionName} Available",
                    color = TextPrimary,
                    fontSize = 20.sp,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center
                )
                Spacer(Modifier.height(6.dp))
                Text(
                    text = "Installed: v${BuildConfig.VERSION_NAME}",
                    color = IceMint,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.SemiBold
                )
                Spacer(Modifier.height(14.dp))
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = DeepMidnight,
                    border = BorderStroke(1.dp, MidnightBorder),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(
                        text = release.releaseNotes,
                        color = TextSecondary,
                        fontSize = 13.sp,
                        lineHeight = 19.sp,
                        modifier = Modifier.padding(14.dp)
                    )
                }
                val shortSha256 = com.jumpropeai.update.AppUpdateChecker.formatTruncatedSha256(release.sha256Digest)
                if (shortSha256 != null) {
                    Spacer(Modifier.height(10.dp))
                    Text(
                        text = "SHA-256: $shortSha256",
                        color = TextSecondary,
                        fontSize = 11.sp,
                        fontFamily = androidx.compose.ui.text.font.FontFamily.Monospace,
                        textAlign = TextAlign.Center
                    )
                }
                Spacer(Modifier.height(20.dp))
                Button(
                    onClick = onDownloadApk,
                    shape = CircleShape,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = IceMint,
                        contentColor = DeepMidnight
                    ),
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(50.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Download,
                        contentDescription = null,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = if (release.apkSizeMb > 0f) {
                            String.format(Locale.US, "Download Release APK (%.1f MB)", release.apkSizeMb)
                        } else {
                            "Download Release APK"
                        },
                        fontSize = 15.sp,
                        fontWeight = FontWeight.Bold
                    )
                }
                Spacer(Modifier.height(8.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    TextButton(onClick = onOpenReleasePage) {
                        Text("Release Notes", color = IceMint, fontSize = 13.sp)
                    }
                    TextButton(onClick = onDismiss) {
                        Text("Later", color = TextSecondary, fontSize = 13.sp)
                    }
                }
            }
        }
    }
}

private fun formatElapsedTimer(ms: Long): String {
    val totalSec = (ms / 1000L).coerceAtLeast(0L)
    val mins = totalSec / 60L
    val secs = totalSec % 60L
    return String.format(Locale.US, "%02d:%02d", mins, secs)
}

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}

private fun Context.openExternalUrl(url: String) {
    val safeUrl = com.jumpropeai.update.AppUpdateChecker.validateReleasePageUrl(url)
        ?: com.jumpropeai.update.AppUpdateChecker.validateApkDownloadUrl(url)
        ?: return
    runCatching {
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(safeUrl)).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        startActivity(intent)
    }
}

private fun Context.resolveDisplayName(uri: Uri): String {
    return runCatching {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    }.getOrNull() ?: "Video Recording"
}

package com.jumpropeai.ui.studio

import com.jumpropeai.debug.DevBlackBox

import android.graphics.RectF
import android.net.Uri
import android.os.SystemClock
import android.view.HapticFeedbackConstants
import android.view.TextureView
import androidx.annotation.OptIn
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ChevronLeft
import androidx.compose.material.icons.rounded.ChevronRight
import androidx.compose.material.icons.rounded.KeyboardArrowDown
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Repeat
import androidx.compose.material.icons.rounded.SkipNext
import androidx.compose.material.icons.rounded.SkipPrevious
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.min
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.media3.common.MediaItem
import androidx.media3.common.PlaybackException
import androidx.media3.common.PlaybackParameters
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.exoplayer.SeekParameters
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ui.shared.RopeArcProjection
import com.jumpropeai.ui.shared.RopePhaseKalmanSolver
import com.jumpropeai.ui.shared.SignatureGender
import com.jumpropeai.ui.shared.SkeletonCoordinateMapper
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.shared.SkeletonStyleRenderer
import com.jumpropeai.ui.shared.StudioPoseRenderMode
import com.jumpropeai.ui.shared.resolveBracketingPoseFrames
import com.jumpropeai.ui.theme.DeepMidnight
import com.jumpropeai.ui.theme.IceMint
import com.jumpropeai.ui.theme.IceMintSoft
import com.jumpropeai.ui.theme.MidnightBorder
import com.jumpropeai.ui.theme.MidnightElevated
import com.jumpropeai.ui.theme.MidnightSurface
import com.jumpropeai.ui.theme.TextPrimary
import com.jumpropeai.ui.theme.TextSecondary
import com.jumpropeai.video.VideoAnalysisResult
import com.jumpropeai.video.VideoTelemetryEvent
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max

private val TripMarkerCoral = Color(0xFFFB7185)
private val TrickMarkerGold = Color(0xFFF59E0B)
private const val AB_LOOP_HALF_WINDOW_MS = 1_500L
private const val DRAG_SEEK_THROTTLE_MS = 50L
private const val EXTERNAL_SCRUB_NOTIFY_INTERVAL_MS = 120L
private const val TWO_PI_F = (2.0 * PI).toFloat()
private const val HALF_PI_F = (PI / 2.0).toFloat()

/**
 * Jumpvex v20 ([UI-16]) — 60 FPS Sub-Frame Interpolated VAR Studio Player with 3D Rope Phase Arc,
 * 1-Tap Trick/Trip A-B Looper, Fast Sync Scrubbing + Exact Release Seek, WCAG AA >= 48dp Controls,
 * and Bot-gated Avatar Skin Bar.
 */
@Composable
fun StudioVideoPlayer(
    sourceUri: Uri,
    durationMs: Long,
    poseFrames: List<PoseFrame>,
    scrubTimeMs: Long,
    onScrubTimeChanged: (Long) -> Unit,
    isPortrait: Boolean,
    result: VideoAnalysisResult? = null,
    selectedSkeletonStyle: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME,
    onSelectSkeletonStyle: (SkeletonStyle) -> Unit = {},
    selectedSignatureGender: SignatureGender = SignatureGender.AUTO,
    onSelectSignatureGender: (SignatureGender) -> Unit = {},
    poseRenderMode: StudioPoseRenderMode = StudioPoseRenderMode.VIDEO_AND_POSE,
    onSelectPoseRenderMode: (StudioPoseRenderMode) -> Unit = {},
    onPlaybackStateChanged: (Boolean) -> Unit = {},
    forcePause: Boolean = false,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val view = LocalView.current
    val haptics = LocalHapticFeedback.current
    val exoPlayer = remember(sourceUri) {
        ExoPlayer.Builder(context.applicationContext).build().apply {
            repeatMode = Player.REPEAT_MODE_ONE
            playWhenReady = false
            setMediaItem(MediaItem.fromUri(sourceUri))
            prepare()
        }
    }
    var boundTextureView by remember(sourceUri) { mutableStateOf<TextureView?>(null) }
    var hasAppliedInitialSeek by remember(sourceUri) { mutableStateOf(false) }
    var isPrepared by remember(sourceUri) { mutableStateOf(false) }
    var isPlaying by remember(sourceUri) { mutableStateOf(false) }
    var isDraggingTimeline by remember(sourceUri) { mutableStateOf(false) }
    var displayTimeMs by remember(sourceUri) { mutableLongStateOf(scrubTimeMs) }

    // 1-Tap Trick/Trip A-B Looper state
    var abLoopEnabled by remember(sourceUri) { mutableStateOf(false) }
    var abLoopStartMs by remember(sourceUri) { mutableLongStateOf(0L) }
    var abLoopEndMs by remember(sourceUri) { mutableLongStateOf(0L) }

    // Zero-GC 60 FPS skeleton + 3D rope arc renderer instances
    val skeletonRenderer = remember(sourceUri) { SkeletonStyleRenderer(offlineZeroLag = true) }
    val ropePhaseSolver = remember(sourceUri) { RopePhaseKalmanSolver() }
    val poseDestRect = remember { RectF() }
    val poseBracketIndices = remember { IntArray(2) }
    val videoClipTransform = remember { FloatArray(SkeletonCoordinateMapper.TRANSFORM_ARRAY_SIZE) }

    LaunchedEffect(scrubTimeMs, isPlaying, isDraggingTimeline) {
        if (!isPlaying && !isDraggingTimeline) {
            displayTimeMs = scrubTimeMs
        }
    }

    LaunchedEffect(forcePause, exoPlayer) {
        if (forcePause) {
            runCatching { if (exoPlayer.isPlaying) exoPlayer.pause() }
            if (isPlaying) {
                isPlaying = false
                onPlaybackStateChanged(false)
            }
        }
    }
    var playbackSpeed by remember { mutableFloatStateOf(0.5f) }
    var speedMenuExpanded by remember { mutableStateOf(false) }
    var isExpandedPlayer by remember { mutableStateOf(false) }
    var isPipCornerMode by remember { mutableStateOf(false) }

    var lastAvatarStyle by remember {
        mutableStateOf(
            if (StudioErgonomics.isBotAvatarStyle(selectedSkeletonStyle)) {
                selectedSkeletonStyle
            } else {
                SkeletonStyle.SIGNATURE_JUMPVEX
            }
        )
    }
    LaunchedEffect(selectedSkeletonStyle) {
        if (StudioErgonomics.isBotAvatarStyle(selectedSkeletonStyle) && lastAvatarStyle != selectedSkeletonStyle) {
            lastAvatarStyle = selectedSkeletonStyle
        }
    }
    val isBotActive = StudioErgonomics.isBotAvatarStyle(selectedSkeletonStyle)

    val frameStepMs = remember(poseFrames) {
        StudioErgonomics.inferFrameStepMs(poseFrames)
    }
    val timelineMarkers = remember(result, durationMs) {
        StudioErgonomics.extractTimelineMarkers(
            durationMs = durationMs,
            events = result?.telemetryEvents.orEmpty(),
            points = result?.telemetrySeries?.points.orEmpty()
        )
    }

    val currentScrubTimeState by rememberUpdatedState(scrubTimeMs)
    val currentMarkersState by rememberUpdatedState(timelineMarkers)
    val currentOnScrubChanged by rememberUpdatedState(onScrubTimeChanged)
    val currentPlaybackSpeed by rememberUpdatedState(playbackSpeed)
    val currentAbLoopEnabled by rememberUpdatedState(abLoopEnabled)
    val currentAbLoopStartMs by rememberUpdatedState(abLoopStartMs)
    val currentAbLoopEndMs by rememberUpdatedState(abLoopEndMs)
    val currentResult by rememberUpdatedState(result)
    val currentOnPlaybackStateChanged by rememberUpdatedState(onPlaybackStateChanged)

    fun triggerTickHaptic() {
        view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
    }

    fun pauseIfPlaying() {
        if (isPlaying) {
            runCatching { exoPlayer.pause() }
            isPlaying = false
            currentOnScrubChanged(displayTimeMs)
        }
    }

    fun stepFrame(deltaFrames: Int) {
        pauseIfPlaying()
        val next = StudioErgonomics.stepFrameTimestampMs(
            currentMs = displayTimeMs,
            durationMs = durationMs,
            deltaFrames = deltaFrames,
            frameStepMs = frameStepMs
        )
        triggerTickHaptic()
        displayTimeMs = next
        onScrubTimeChanged(next)
        if (isPrepared) exoPlayer.seekToSafe(next, exact = true)
    }

    fun configureAbLoopAround(anchorMs: Long) {
        val safeDur = durationMs.coerceAtLeast(1L)
        val clampedAnchor = anchorMs.coerceIn(0L, safeDur)
        val start = (clampedAnchor - AB_LOOP_HALF_WINDOW_MS).coerceIn(0L, safeDur)
        val end = (clampedAnchor + AB_LOOP_HALF_WINDOW_MS).coerceIn(start, safeDur)
        if (end - start >= 200L) {
            abLoopStartMs = start
            abLoopEndMs = end
        } else {
            abLoopStartMs = 0L
            abLoopEndMs = safeDur
        }
    }

    fun jumpToAdjacentMarker(direction: Int) {
        val markers = currentMarkersState
        if (markers.isEmpty()) return
        val curMs = displayTimeMs
        val target = if (direction < 0) {
            markers.lastOrNull { it.timestampMs < curMs - 60L } ?: markers.last()
        } else {
            markers.firstOrNull { it.timestampMs > curMs + 60L } ?: markers.first()
        }
        triggerTickHaptic()
        if (abLoopEnabled) {
            configureAbLoopAround(target.timestampMs)
            val seekTarget = abLoopStartMs
            displayTimeMs = seekTarget
            currentOnScrubChanged(seekTarget)
            if (isPrepared) exoPlayer.seekToSafe(seekTarget, exact = true)
        } else {
            pauseIfPlaying()
            displayTimeMs = target.timestampMs
            currentOnScrubChanged(target.timestampMs)
            if (isPrepared) exoPlayer.seekToSafe(target.timestampMs, exact = true)
        }
    }

    fun toggleAbLoop() {
        triggerTickHaptic()
        if (abLoopEnabled) {
            abLoopEnabled = false
            DevBlackBox.logUiTap("studio_ab_loop", "off")
            return
        }
        val nearestMarker = findNearestMarker(currentMarkersState, displayTimeMs, maxDeltaMs = AB_LOOP_HALF_WINDOW_MS)
        val anchor = nearestMarker?.timestampMs ?: displayTimeMs
        configureAbLoopAround(anchor)
        abLoopEnabled = true
        DevBlackBox.logUiTap("studio_ab_loop", "on")
        val startMs = abLoopStartMs
        displayTimeMs = startMs
        currentOnScrubChanged(startMs)
        if (isPrepared) {
            exoPlayer.seekToSafe(startMs, exact = true)
            if (!isPlaying && !forcePause) {
                applySpeedSafe(exoPlayer, playbackSpeed)
                runCatching { exoPlayer.play() }
                isPlaying = true
            }
        }
    }

    // Determine upright aspect ratio from pose frames or preview bitmap (fallback 9:16 or 16:9)
    val videoAspect = remember(poseFrames, result, isPortrait) {
        val samplePose = poseFrames.firstOrNull { it.imageWidth > 0 && it.imageHeight > 0 }
        val raw = when {
            samplePose != null -> samplePose.imageWidth.toFloat() / samplePose.imageHeight.toFloat()
            result?.finalPreviewBitmap != null && !result.finalPreviewBitmap.isRecycled && result.finalPreviewBitmap.height > 0 ->
                result.finalPreviewBitmap.width.toFloat() / result.finalPreviewBitmap.height.toFloat()
            isPortrait -> 9f / 16f
            else -> 16f / 9f
        }
        raw.coerceIn(0.4f, 2.5f)
    }

    LaunchedEffect(isPlaying) {
        onPlaybackStateChanged(isPlaying)
    }

    DisposableEffect(sourceUri, exoPlayer) {
        val playerListener = object : Player.Listener {
            override fun onPlaybackStateChanged(playbackState: Int) {
                when (playbackState) {
                    Player.STATE_READY -> {
                        isPrepared = true
                        if (!hasAppliedInitialSeek) {
                            hasAppliedInitialSeek = true
                            exoPlayer.seekToSafe(currentScrubTimeState, exact = true)
                        }
                    }
                    Player.STATE_IDLE -> {
                        isPrepared = false
                        isPlaying = false
                        currentOnPlaybackStateChanged(false)
                    }
                    else -> Unit
                }
            }

            override fun onPlayerError(error: PlaybackException) {
                isPrepared = false
                isPlaying = false
                currentOnPlaybackStateChanged(false)
            }
        }
        exoPlayer.addListener(playerListener)
        if (exoPlayer.playbackState == Player.STATE_READY) {
            isPrepared = true
            if (!hasAppliedInitialSeek) {
                hasAppliedInitialSeek = true
                exoPlayer.seekToSafe(currentScrubTimeState, exact = true)
            }
        }
        onDispose {
            isPrepared = false
            isPlaying = false
            currentOnPlaybackStateChanged(false)
            skeletonRenderer.reset()
            ropePhaseSolver.reset()
            runCatching { exoPlayer.pause() }
            runCatching { boundTextureView?.let { exoPlayer.clearVideoTextureView(it) } }
            boundTextureView = null
            runCatching { exoPlayer.clearVideoSurface() }
            runCatching { exoPlayer.removeListener(playerListener) }
            runCatching { exoPlayer.release() }
        }
    }

    DisposableEffect(lifecycleOwner, exoPlayer) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_PAUSE || event == Lifecycle.Event.ON_STOP) {
                runCatching { exoPlayer.pause() }
                if (isPlaying) {
                    isPlaying = false
                    currentOnPlaybackStateChanged(false)
                }
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
        }
    }

    // 60 FPS withFrameNanos sub-frame clock + 3D RopePhaseKalmanSolver + A-B Looper
    LaunchedEffect(isPlaying, isPrepared, exoPlayer, durationMs) {
        if (!isPlaying || !isPrepared) return@LaunchedEffect
        val safeDur = max(1L, durationMs)
        var lastFrameNanos = 0L
        var smoothMs = displayTimeMs.toDouble().coerceIn(0.0, safeDur.toDouble())
        var lastNotifiedWallMs = 0L
        var prevTickMs = displayTimeMs
        var lastAbLoopSeekNanos = 0L

        while (isPlaying && isPrepared) {
            withFrameNanos { frameNanos ->
                val rawPos = runCatching { exoPlayer.currentPosition }
                    .getOrDefault(smoothMs.toLong())
                    .coerceIn(0L, safeDur)

                val dtSec = if (lastFrameNanos == 0L) {
                    0.016f
                } else {
                    ((frameNanos - lastFrameNanos).coerceIn(0L, 100_000_000L) / 1_000_000_000f)
                }
                lastFrameNanos = frameNanos

                val spd = currentPlaybackSpeed.coerceIn(0.25f, 2.0f)
                smoothMs += dtSec.toDouble() * 1000.0 * spd.toDouble()

                // Tight hardware-clock PLL lock: smooth pull inside 35 ms, instant snap beyond 35 ms
                val driftMs = rawPos.toDouble() - smoothMs
                if (abs(driftMs) > 35.0) {
                    smoothMs = rawPos.toDouble()
                } else {
                    smoothMs += driftMs * 0.35
                }

                // Enforce 1-Tap A-B Loop window with 250ms re-seek guard to prevent async seek thrashing
                if (currentAbLoopEnabled && currentAbLoopEndMs > currentAbLoopStartMs) {
                    if (rawPos < currentAbLoopEndMs - 100L) {
                        lastAbLoopSeekNanos = 0L
                    }
                    val seekCooldownElapsed = lastAbLoopSeekNanos == 0L ||
                        (frameNanos - lastAbLoopSeekNanos) >= 250_000_000L
                    if (seekCooldownElapsed &&
                        (smoothMs >= currentAbLoopEndMs.toDouble() || rawPos >= currentAbLoopEndMs)
                    ) {
                        lastAbLoopSeekNanos = frameNanos
                        exoPlayer.seekToSafe(currentAbLoopStartMs, exact = true)
                        smoothMs = currentAbLoopStartMs.toDouble()
                        prevTickMs = currentAbLoopStartMs
                    }
                } else {
                    lastAbLoopSeekNanos = 0L
                }

                val clampedMs = smoothMs.toLong().coerceIn(0L, safeDur)
                displayTimeMs = clampedMs

                // Advance Zero-GC RopePhaseKalmanSolver at 60 FPS
                val res = currentResult
                val events = res?.telemetryEvents
                val localRpm = resolveCadenceRpm(events, clampedMs, res?.averageRpm ?: 0)
                if (localRpm > 0f) {
                    ropePhaseSolver.updateFromSpm(localRpm)
                    ropePhaseSolver.predict(dtSec * spd)
                    val passes = res?.visualPassTimestampsMs
                    if (crossedTimestampInRange(passes, prevTickMs, clampedMs) ||
                        crossedEventInRange(events, prevTickMs, clampedMs)
                    ) {
                        ropePhaseSolver.updateFromJumpPeak()
                    }
                }
                prevTickMs = clampedMs

                val nowWallMs = SystemClock.uptimeMillis()
                if (clampedMs != currentScrubTimeState &&
                    (nowWallMs - lastNotifiedWallMs >= EXTERNAL_SCRUB_NOTIFY_INTERVAL_MS ||
                        abs(clampedMs - currentScrubTimeState) >= 250L)
                ) {
                    lastNotifiedWallMs = nowWallMs
                    currentOnScrubChanged(clampedMs)
                }
            }
        }
    }

    val showVideoLayer = poseRenderMode != StudioPoseRenderMode.SKELETON_ONLY
    val showPoseLayer = poseRenderMode != StudioPoseRenderMode.VIDEO_ONLY
    val showAvatarSkinBar = StudioErgonomics.shouldShowAvatarSkinBar(
        poseRenderMode = poseRenderMode,
        selectedStyle = selectedSkeletonStyle,
        botToggleEnabled = isBotActive
    )

    Surface(
        shape = RoundedCornerShape(18.dp),
        color = MidnightSurface,
        border = BorderStroke(1.dp, MidnightBorder),
        modifier = modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(8.dp)) {
            val containerHeight = if (isPortrait) {
                if (isExpandedPlayer) 320.dp else 196.dp
            } else {
                if (isExpandedPlayer) 256.dp else 168.dp
            }

            // Fit-Inside Pillarbox Container
            BoxWithConstraints(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(containerHeight)
                    .clip(RoundedCornerShape(12.dp))
                    .background(Color.Black),
                contentAlignment = Alignment.Center
            ) {
                val fitW = min(maxWidth, maxHeight * videoAspect)
                val fitH = fitW / videoAspect

                // Single Aspect-Locked Box wrapping both TextureView and 60 FPS Interpolated Pose + Rope Arc Canvas
                Box(
                    modifier = Modifier
                        .width(fitW)
                        .height(fitH)
                        .background(Color.Black)
                ) {
                    key(sourceUri) {
                        AndroidView(
                            factory = { ctx ->
                                TextureView(ctx).also { tv ->
                                    boundTextureView = tv
                                    runCatching { exoPlayer.setVideoTextureView(tv) }
                                }
                            },
                            update = { tv ->
                                if (boundTextureView !== tv) {
                                    boundTextureView = tv
                                    runCatching { exoPlayer.setVideoTextureView(tv) }
                                }
                                if (isPrepared && !isPlaying && !isDraggingTimeline) {
                                    val currentPos = runCatching { exoPlayer.currentPosition }.getOrNull() ?: return@AndroidView
                                    val diff = abs(currentPos - scrubTimeMs)
                                    if (diff >= 25L) {
                                        exoPlayer.seekToSafe(scrubTimeMs, exact = true)
                                    }
                                }
                            },
                            onRelease = { tv ->
                                runCatching { exoPlayer.clearVideoTextureView(tv) }
                                if (boundTextureView === tv) {
                                    boundTextureView = null
                                }
                            },
                            modifier = Modifier
                                .fillMaxSize()
                                .alpha(if (showVideoLayer) 1f else 0f)
                        )
                    }

                    val displayTimeProvider = remember(sourceUri) { { displayTimeMs } }
                    if (showPoseLayer) {
                        val useCornerPip = (poseRenderMode == StudioPoseRenderMode.VIDEO_AND_POSE && isPipCornerMode)
                        val avatarOpacity = if (poseRenderMode == StudioPoseRenderMode.SKELETON_ONLY || useCornerPip) {
                            1.0f
                        } else {
                            SkeletonCoordinateMapper.HOLOGRAM_AVATAR_OPACITY
                        }

                        if (useCornerPip) {
                            Surface(
                                shape = RoundedCornerShape(14.dp),
                                color = DeepMidnight.copy(alpha = 0.92f),
                                border = BorderStroke(1.2.dp, IceMint.copy(alpha = 0.72f)),
                                modifier = Modifier
                                    .align(Alignment.TopEnd)
                                    .padding(8.dp)
                                    .fillMaxWidth(0.26f)
                                    .aspectRatio(1f / 1.40f)
                            ) {
                                Box(modifier = Modifier.fillMaxSize()) {
                                    StudioPoseOverlayCanvas(
                                        displayTimeMsProvider = displayTimeProvider,
                                        poseFrames = poseFrames,
                                        timelineMarkers = timelineMarkers,
                                        result = result,
                                        skeletonRenderer = skeletonRenderer,
                                        ropePhaseSolver = ropePhaseSolver,
                                        poseDestRect = poseDestRect,
                                        poseBracketIndices = poseBracketIndices,
                                        videoClipTransform = videoClipTransform,
                                        showVideoLayer = showVideoLayer,
                                        isPlaying = isPlaying,
                                        selectedSkeletonStyle = selectedSkeletonStyle,
                                        selectedSignatureGender = selectedSignatureGender,
                                        avatarOpacity = avatarOpacity,
                                        modifier = Modifier.fillMaxSize()
                                    )
                                    Text(
                                        text = selectedSkeletonStyle.label.uppercase(Locale.US),
                                        color = IceMint.copy(alpha = 0.85f),
                                        fontSize = 8.sp,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        softWrap = false,
                                        modifier = Modifier
                                            .align(Alignment.TopStart)
                                            .padding(horizontal = 6.dp, vertical = 4.dp)
                                    )
                                }
                            }
                        } else {
                            StudioPoseOverlayCanvas(
                                displayTimeMsProvider = displayTimeProvider,
                                poseFrames = poseFrames,
                                timelineMarkers = timelineMarkers,
                                result = result,
                                skeletonRenderer = skeletonRenderer,
                                ropePhaseSolver = ropePhaseSolver,
                                poseDestRect = poseDestRect,
                                poseBracketIndices = poseBracketIndices,
                                videoClipTransform = videoClipTransform,
                                showVideoLayer = showVideoLayer,
                                isPlaying = isPlaying,
                                selectedSkeletonStyle = selectedSkeletonStyle,
                                selectedSignatureGender = selectedSignatureGender,
                                avatarOpacity = avatarOpacity,
                                modifier = Modifier.fillMaxSize()
                            )
                        }
                    }
                }

                // Top-left tabular fixed-width timestamp pill + separate jump/trick badge (quantized 20 Hz while playing)
                val timestampTimeProvider = remember(sourceUri) { { displayTimeMs } }
                StudioTimestampAndBadgeOverlay(
                    displayTimeMsProvider = timestampTimeProvider,
                    isPlaying = isPlaying,
                    durationMs = durationMs,
                    result = result,
                    timelineMarkers = timelineMarkers,
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(6.dp)
                )

                // Top-right Expand/Compact pill (>= 48dp touch target)
                Surface(
                    onClick = {
                        triggerTickHaptic()
                        isExpandedPlayer = !isExpandedPlayer
                    },
                    shape = CircleShape,
                    color = DeepMidnight.copy(alpha = 0.82f),
                    border = BorderStroke(1.dp, MidnightBorder),
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(4.dp)
                        .defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                ) {
                    Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)) {
                        Text(
                            text = if (isExpandedPlayer) "Compact" else "Expand",
                            color = TextPrimary,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            softWrap = false
                        )
                    }
                }
            }

            Spacer(Modifier.height(6.dp))

            // Interactive VAR Timeline with Trip/Trick Markers, A-B Loop Band, & Fast Sync + Exact Release Scrubbing
            val tripTrianglePath = remember { Path() }
            var dragPrevMs by remember { mutableLongStateOf(0L) }
            var lastDragSeekWallMs by remember { mutableLongStateOf(0L) }
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .background(DeepMidnight)
                    .padding(horizontal = 8.dp, vertical = 4.dp)
            ) {
                Column(modifier = Modifier.fillMaxWidth()) {
                    Canvas(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(48.dp)
                            .pointerInput(sourceUri, durationMs) {
                                detectTapGestures { offset ->
                                    if (durationMs <= 0L) return@detectTapGestures
                                    pauseIfPlaying()
                                    val frac = (offset.x / size.width.coerceAtLeast(1)).coerceIn(0f, 1f)
                                    val nextMs = (frac * durationMs).toLong().coerceIn(0L, durationMs)
                                    val prevMs = displayTimeMs
                                    val tappedNear = findNearestMarker(currentMarkersState, nextMs, maxDeltaMs = 180L)
                                    val targetMs = tappedNear?.timestampMs ?: nextMs
                                    if (tappedNear != null || StudioErgonomics.findCrossedMarker(prevMs, targetMs, currentMarkersState) != null) {
                                        triggerTickHaptic()
                                    }
                                    displayTimeMs = targetMs
                                    currentOnScrubChanged(targetMs)
                                    if (isPrepared) exoPlayer.seekToSafe(targetMs, exact = true)
                                }
                            }
                            .pointerInput(sourceUri, durationMs) {
                                detectHorizontalDragGestures(
                                    onDragStart = {
                                        isDraggingTimeline = true
                                        pauseIfPlaying()
                                        dragPrevMs = displayTimeMs
                                        lastDragSeekWallMs = 0L
                                    },
                                    onDragEnd = {
                                        isDraggingTimeline = false
                                        // Seek release (onValueChangeFinished equivalent): switch to SeekParameters.EXACT
                                        if (isPrepared) {
                                            exoPlayer.seekToSafe(dragPrevMs, exact = true)
                                        }
                                    },
                                    onDragCancel = {
                                        isDraggingTimeline = false
                                        if (isPrepared) {
                                            exoPlayer.seekToSafe(dragPrevMs, exact = true)
                                        }
                                    },
                                    onHorizontalDrag = { change, _ ->
                                        change.consume()
                                        if (durationMs <= 0L) return@detectHorizontalDragGestures
                                        val frac = (change.position.x / size.width.coerceAtLeast(1)).coerceIn(0f, 1f)
                                        val nextMs = (frac * durationMs).toLong().coerceIn(0L, durationMs)
                                        if (StudioErgonomics.findCrossedMarker(dragPrevMs, nextMs, currentMarkersState) != null) {
                                            triggerTickHaptic()
                                        }
                                        dragPrevMs = nextMs
                                        displayTimeMs = nextMs
                                        currentOnScrubChanged(nextMs)
                                        val nowWallMs = SystemClock.uptimeMillis()
                                        // Active scrubbing: SeekParameters.CLOSEST_SYNC avoids keyframe stalls
                                        if (isPrepared && (nowWallMs - lastDragSeekWallMs >= DRAG_SEEK_THROTTLE_MS)) {
                                            lastDragSeekWallMs = nowWallMs
                                            exoPlayer.seekToSafe(nextMs, exact = false)
                                        }
                                    }
                                )
                            }
                    ) {
                        val w = size.width
                        val h = size.height
                        if (w <= 12f || h <= 0f) return@Canvas
                        val trackH = 6f
                        val trackTop = (h - trackH) * 0.5f
                        val safeDur = durationMs.coerceAtLeast(1L).toFloat()
                        val progressFrac = if (durationMs > 0L) {
                            (displayTimeMs.toFloat() / safeDur).coerceIn(0f, 1f)
                        } else {
                            0f
                        }

                        // Background track
                        drawRoundRect(
                            color = MidnightElevated,
                            topLeft = Offset(0f, trackTop),
                            size = Size(w, trackH)
                        )
                        // Active progress fill
                        drawRoundRect(
                            color = IceMint.copy(alpha = 0.72f),
                            topLeft = Offset(0f, trackTop),
                            size = Size(w * progressFrac, trackH)
                        )

                        // Active A-B Loop highlight window
                        if (abLoopEnabled && abLoopEndMs > abLoopStartMs && durationMs > 0L) {
                            val startX = ((abLoopStartMs.toFloat() / safeDur) * w).coerceIn(0f, w)
                            val endX = ((abLoopEndMs.toFloat() / safeDur) * w).coerceIn(startX, w)
                            drawRect(
                                color = TrickMarkerGold.copy(alpha = 0.24f),
                                topLeft = Offset(startX, trackTop - 5f),
                                size = Size((endX - startX).coerceAtLeast(2f), trackH + 10f)
                            )
                            drawLine(
                                color = TrickMarkerGold,
                                start = Offset(startX, trackTop - 6f),
                                end = Offset(startX, trackTop + trackH + 6f),
                                strokeWidth = 2.4f
                            )
                            drawLine(
                                color = TrickMarkerGold,
                                start = Offset(endX, trackTop - 6f),
                                end = Offset(endX, trackTop + trackH + 6f),
                                strokeWidth = 2.4f
                            )
                        }

                        // Trip (Coral triangle) & Trick (Gold dot) markers
                        for (i in timelineMarkers.indices) {
                            val marker = timelineMarkers[i]
                            val mx = (marker.fraction * w).coerceIn(4f, w - 4f)
                            if (marker.type == TimelineMarkerType.TRIP) {
                                tripTrianglePath.reset()
                                tripTrianglePath.moveTo(mx, trackTop - 9f)
                                tripTrianglePath.lineTo(mx - 5f, trackTop - 1f)
                                tripTrianglePath.lineTo(mx + 5f, trackTop - 1f)
                                tripTrianglePath.close()
                                drawPath(tripTrianglePath, color = TripMarkerCoral)
                                drawLine(
                                    color = TripMarkerCoral,
                                    start = Offset(mx, trackTop),
                                    end = Offset(mx, trackTop + trackH),
                                    strokeWidth = 2.5f
                                )
                            } else {
                                drawCircle(
                                    color = TrickMarkerGold,
                                    radius = 4.2f,
                                    center = Offset(mx, trackTop + trackH + 6f)
                                )
                            }
                        }

                        // Scrubber playhead handle
                        val headX = (progressFrac * w).coerceIn(6f, w - 6f)
                        drawLine(
                            color = Color.White,
                            start = Offset(headX, 2f),
                            end = Offset(headX, h - 2f),
                            strokeWidth = 2.4f
                        )
                        drawCircle(
                            color = IceMint,
                            radius = 6f,
                            center = Offset(headX, h * 0.5f)
                        )
                    }

                    if (timelineMarkers.isNotEmpty() || abLoopEnabled) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            val tripCount = remember(timelineMarkers) {
                                timelineMarkers.count { it.type == TimelineMarkerType.TRIP }
                            }
                            val trickCount = remember(timelineMarkers) {
                                timelineMarkers.count { it.type == TimelineMarkerType.TRICK }
                            }
                            Text(
                                text = if (abLoopEnabled) {
                                    String.format(
                                        Locale.US,
                                        "Loop %.1fs - %.1fs",
                                        abLoopStartMs / 1000.0,
                                        abLoopEndMs / 1000.0
                                    )
                                } else {
                                    "$trickCount Tricks  •  $tripCount Trips"
                                },
                                color = if (abLoopEnabled) TrickMarkerGold else TextSecondary,
                                style = TextStyle(
                                    fontFeatureSettings = "tnum",
                                    fontSize = 12.sp,
                                    fontWeight = if (abLoopEnabled) FontWeight.Bold else FontWeight.Normal
                                ),
                                maxLines = 1,
                                softWrap = false
                            )
                            Text(
                                text = "${frameStepMs}ms/frame",
                                color = IceMint.copy(alpha = 0.85f),
                                style = TextStyle(
                                    fontFeatureSettings = "tnum",
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.SemiBold
                                ),
                                maxLines = 1,
                                softWrap = false
                            )
                        }
                    }
                }
            }

            Spacer(Modifier.height(6.dp))

            // Row 1: [-1 Frame], Play/Pause, [+1 Frame], & Speed Dropdown (all >= 48dp WCAG AA touch targets)
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Surface(
                        onClick = { stepFrame(-1) },
                        shape = RoundedCornerShape(12.dp),
                        color = MidnightElevated,
                        border = BorderStroke(1.dp, MidnightBorder),
                        modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(2.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.SkipPrevious,
                                contentDescription = "Previous frame",
                                tint = TextPrimary,
                                modifier = Modifier.size(16.dp)
                            )
                            Text(
                                text = "-1 Frame",
                                color = TextPrimary,
                                style = TextStyle(
                                    fontFeatureSettings = "tnum",
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.Bold
                                ),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }

                    Surface(
                        onClick = {
                            if (!isPrepared) return@Surface
                            triggerTickHaptic()
                            if (isPlaying) {
                                runCatching { exoPlayer.pause() }
                                isPlaying = false
                            } else {
                                if (forcePause) return@Surface
                                if (abLoopEnabled && abLoopEndMs > abLoopStartMs &&
                                    (displayTimeMs < abLoopStartMs || displayTimeMs >= abLoopEndMs)
                                ) {
                                    exoPlayer.seekToSafe(abLoopStartMs, exact = true)
                                    displayTimeMs = abLoopStartMs
                                    onScrubTimeChanged(abLoopStartMs)
                                }
                                applySpeedSafe(exoPlayer, playbackSpeed)
                                runCatching { exoPlayer.play() }
                                isPlaying = true
                            }
                        },
                        shape = CircleShape,
                        color = IceMint,
                        modifier = Modifier.size(48.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = if (isPlaying) Icons.Rounded.Pause else Icons.Rounded.PlayArrow,
                                contentDescription = if (isPlaying) "Pause" else "Play",
                                tint = DeepMidnight,
                                modifier = Modifier.size(26.dp)
                            )
                        }
                    }

                    Surface(
                        onClick = { stepFrame(1) },
                        shape = RoundedCornerShape(12.dp),
                        color = MidnightElevated,
                        border = BorderStroke(1.dp, MidnightBorder),
                        modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(2.dp)
                        ) {
                            Text(
                                text = "+1 Frame",
                                color = TextPrimary,
                                style = TextStyle(
                                    fontFeatureSettings = "tnum",
                                    fontSize = 11.sp,
                                    fontWeight = FontWeight.Bold
                                ),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Icon(
                                imageVector = Icons.Rounded.SkipNext,
                                contentDescription = "Next frame",
                                tint = TextPrimary,
                                modifier = Modifier.size(16.dp)
                            )
                        }
                    }
                }

                // 1-Button Speed Dropdown (0.25x, 0.5x, 0.75x, 1.0x) — >= 48dp touch target
                Box {
                    Surface(
                        onClick = { speedMenuExpanded = true },
                        shape = RoundedCornerShape(12.dp),
                        color = MidnightElevated,
                        border = BorderStroke(1.dp, IceMint.copy(alpha = 0.5f)),
                        modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = formatSpeedLabel(playbackSpeed),
                                color = IceMint,
                                style = TextStyle(
                                    fontFeatureSettings = "tnum",
                                    fontSize = 11.5.sp,
                                    fontWeight = FontWeight.Bold
                                ),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            Icon(
                                imageVector = Icons.Rounded.KeyboardArrowDown,
                                contentDescription = "Playback speed",
                                tint = IceMint,
                                modifier = Modifier.size(16.dp)
                            )
                        }
                    }
                    DropdownMenu(
                        expanded = speedMenuExpanded,
                        onDismissRequest = { speedMenuExpanded = false }
                    ) {
                        listOf(0.25f, 0.5f, 0.75f, 1.0f).forEach { spd ->
                            DropdownMenuItem(
                                text = {
                                    Text(
                                        text = formatSpeedLabel(spd),
                                        style = TextStyle(
                                            fontFeatureSettings = "tnum",
                                            fontWeight = if (playbackSpeed == spd) FontWeight.Bold else FontWeight.Normal,
                                            color = if (playbackSpeed == spd) IceMint else TextPrimary
                                        )
                                    )
                                },
                                onClick = {
                                    speedMenuExpanded = false
                                    playbackSpeed = spd
                                    if (isPrepared) {
                                        applySpeedSafe(exoPlayer, spd)
                                    }
                                }
                            )
                        }
                    }
                }
            }

            Spacer(Modifier.height(6.dp))

            // Row 1B: 1-Tap Trick/Trip A-B Looper Controls (<- Marker | Loop ±1.5s | Marker ->), all >= 48dp
            val hasMarkers = timelineMarkers.isNotEmpty()
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    onClick = { if (hasMarkers) jumpToAdjacentMarker(-1) },
                    shape = RoundedCornerShape(12.dp),
                    color = if (hasMarkers) MidnightElevated else DeepMidnight,
                    border = BorderStroke(1.dp, if (hasMarkers) MidnightBorder else MidnightBorder.copy(alpha = 0.5f)),
                    modifier = Modifier
                        .weight(1f)
                        .defaultMinSize(minHeight = 48.dp)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 6.dp),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.ChevronLeft,
                            contentDescription = "Previous marker",
                            tint = if (hasMarkers) TextPrimary else TextSecondary.copy(alpha = 0.45f),
                            modifier = Modifier.size(16.dp)
                        )
                        Text(
                            text = "Marker",
                            color = if (hasMarkers) TextPrimary else TextSecondary.copy(alpha = 0.45f),
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            softWrap = false
                        )
                    }
                }

                Surface(
                    onClick = { toggleAbLoop() },
                    shape = RoundedCornerShape(12.dp),
                    color = if (abLoopEnabled) IceMintSoft else MidnightElevated,
                    border = BorderStroke(
                        1.dp,
                        if (abLoopEnabled) IceMint else MidnightBorder
                    ),
                    modifier = Modifier
                        .weight(1.35f)
                        .defaultMinSize(minHeight = 48.dp)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Repeat,
                            contentDescription = "Toggle A-B loop",
                            tint = if (abLoopEnabled) IceMint else TextPrimary,
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(Modifier.width(4.dp))
                        Text(
                            text = if (abLoopEnabled) "Looping ±1.5s" else "Loop ±1.5s",
                            color = if (abLoopEnabled) IceMint else TextPrimary,
                            style = TextStyle(
                                fontFeatureSettings = "tnum",
                                fontSize = 11.sp,
                                fontWeight = FontWeight.Bold
                            ),
                            maxLines = 1,
                            softWrap = false
                        )
                    }
                }

                Surface(
                    onClick = { if (hasMarkers) jumpToAdjacentMarker(1) },
                    shape = RoundedCornerShape(12.dp),
                    color = if (hasMarkers) MidnightElevated else DeepMidnight,
                    border = BorderStroke(1.dp, if (hasMarkers) MidnightBorder else MidnightBorder.copy(alpha = 0.5f)),
                    modifier = Modifier
                        .weight(1f)
                        .defaultMinSize(minHeight = 48.dp)
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 6.dp),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "Marker",
                            color = if (hasMarkers) TextPrimary else TextSecondary.copy(alpha = 0.45f),
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            softWrap = false
                        )
                        Icon(
                            imageVector = Icons.Rounded.ChevronRight,
                            contentDescription = "Next marker",
                            tint = if (hasMarkers) TextPrimary else TextSecondary.copy(alpha = 0.45f),
                            modifier = Modifier.size(16.dp)
                        )
                    }
                }
            }

            Spacer(Modifier.height(6.dp))

            // Row 2: 3-Mode Pose Toggle (Video | Skeleton | Both) + Bot Toggle (>= 48dp WCAG AA touch targets)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(5.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                StudioPoseRenderMode.entries.forEach { mode ->
                    val selected = poseRenderMode == mode
                    Surface(
                        onClick = {
                            triggerTickHaptic()
                            onSelectPoseRenderMode(mode)
                        },
                        shape = RoundedCornerShape(12.dp),
                        color = if (selected) IceMint else MidnightElevated,
                        border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                        modifier = Modifier
                            .weight(1f)
                            .defaultMinSize(minHeight = 48.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 6.dp, vertical = 6.dp)) {
                            Text(
                                text = mode.label,
                                color = if (selected) DeepMidnight else TextSecondary,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.Bold,
                                maxLines = 1,
                                softWrap = false
                            )
                        }
                    }
                }

                // Bot Toggle (reveals avatar skins row when active)
                Surface(
                    onClick = {
                        if (showPoseLayer) {
                            triggerTickHaptic()
                            onSelectSkeletonStyle(
                                StudioErgonomics.toggleBotMode(
                                    currentStyle = selectedSkeletonStyle,
                                    lastAvatarStyle = lastAvatarStyle
                                )
                            )
                        }
                    },
                    shape = RoundedCornerShape(12.dp),
                    color = when {
                        !showPoseLayer -> DeepMidnight
                        isBotActive -> IceMintSoft
                        else -> MidnightElevated
                    },
                    border = BorderStroke(
                        1.dp,
                        when {
                            !showPoseLayer -> MidnightBorder.copy(alpha = 0.5f)
                            isBotActive -> IceMint
                            else -> MidnightBorder
                        }
                    ),
                    modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                ) {
                    Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)) {
                        Text(
                            text = "Bot",
                            color = when {
                                !showPoseLayer -> TextSecondary.copy(alpha = 0.45f)
                                isBotActive -> IceMint
                                else -> TextPrimary
                            },
                            fontSize = 11.5.sp,
                            fontWeight = FontWeight.ExtraBold,
                            maxLines = 1,
                            softWrap = false
                        )
                    }
                }

                // Corner PiP Toggle (active in Both mode, zero impact on StudioPoseRenderMode contract)
                val pipEnabled = poseRenderMode == StudioPoseRenderMode.VIDEO_AND_POSE
                Surface(
                    onClick = {
                        if (pipEnabled) {
                            triggerTickHaptic()
                            isPipCornerMode = !isPipCornerMode
                        }
                    },
                    shape = RoundedCornerShape(12.dp),
                    color = when {
                        !pipEnabled -> DeepMidnight
                        isPipCornerMode -> IceMintSoft
                        else -> MidnightElevated
                    },
                    border = BorderStroke(
                        1.dp,
                        when {
                            !pipEnabled -> MidnightBorder.copy(alpha = 0.5f)
                            isPipCornerMode -> IceMint
                            else -> MidnightBorder
                        }
                    ),
                    modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                ) {
                    Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)) {
                        Text(
                            text = "PiP",
                            color = when {
                                !pipEnabled -> TextSecondary.copy(alpha = 0.45f)
                                isPipCornerMode -> IceMint
                                else -> TextPrimary
                            },
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            softWrap = false
                        )
                    }
                }
            }

            // Row 3: Avatar Skin Bar — Hidden by default; reveals only when Bot & pose layer are active
            AnimatedVisibility(
                visible = showAvatarSkinBar,
                enter = expandVertically() + fadeIn(),
                exit = shrinkVertically() + fadeOut()
            ) {
                Column {
                    Spacer(Modifier.height(6.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        SignatureGender.entries.forEach { gender ->
                            val selected = selectedSignatureGender == gender
                            Surface(
                                onClick = {
                                    triggerTickHaptic()
                                    onSelectSignatureGender(gender)
                                },
                                shape = RoundedCornerShape(10.dp),
                                color = if (selected) IceMintSoft else DeepMidnight,
                                border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                                modifier = Modifier
                                    .weight(1f)
                                    .defaultMinSize(minHeight = 48.dp)
                            ) {
                                Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)) {
                                    Text(
                                        text = gender.label,
                                        color = if (selected) IceMint else TextSecondary,
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.Bold,
                                        maxLines = 1,
                                        softWrap = false
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

private fun formatSpeedLabel(spd: Float): String = when (spd) {
    0.25f -> "0.25x"
    0.5f -> "0.5x"
    0.75f -> "0.75x"
    else -> "1.0x"
}

@OptIn(UnstableApi::class)
private fun ExoPlayer.seekToSafe(timeMs: Long, exact: Boolean = true) {
    val safeMs = timeMs.coerceAtLeast(0L)
    runCatching {
        setSeekParameters(
            if (exact) SeekParameters.EXACT else SeekParameters.CLOSEST_SYNC
        )
        seekTo(safeMs)
    }
}

private fun applySpeedSafe(player: ExoPlayer, speed: Float) {
    runCatching {
        player.playbackParameters = PlaybackParameters(speed.coerceIn(0.25f, 2.0f))
    }
}

private fun hasPassNearMs(passes: LongArray?, timestampMs: Long, windowMs: Long): Boolean {
    if (passes == null || passes.isEmpty()) return false
    var lo = 0
    var hi = passes.size
    while (lo < hi) {
        val mid = (lo + hi) ushr 1
        if (passes[mid] < timestampMs) lo = mid + 1 else hi = mid
    }
    if (lo < passes.size && abs(passes[lo] - timestampMs) <= windowMs) return true
    if (lo > 0 && abs(passes[lo - 1] - timestampMs) <= windowMs) return true
    return false
}

private fun crossedTimestampInRange(passes: LongArray?, prevMs: Long, nextMs: Long): Boolean {
    if (passes == null || passes.isEmpty() || nextMs <= prevMs) return false
    var lo = 0
    var hi = passes.size
    while (lo < hi) {
        val mid = (lo + hi) ushr 1
        if (passes[mid] <= prevMs) lo = mid + 1 else hi = mid
    }
    return lo < passes.size && passes[lo] <= nextMs
}

private fun crossedEventInRange(events: List<VideoTelemetryEvent>?, prevMs: Long, nextMs: Long): Boolean {
    if (events.isNullOrEmpty() || nextMs <= prevMs) return false
    var lo = 0
    var hi = events.size
    while (lo < hi) {
        val mid = (lo + hi) ushr 1
        if (events[mid].timestampMs <= prevMs) lo = mid + 1 else hi = mid
    }
    return lo < events.size && events[lo].timestampMs <= nextMs
}

private fun findNearestEvent(
    events: List<VideoTelemetryEvent>?,
    timestampMs: Long,
    maxDeltaMs: Long
): VideoTelemetryEvent? {
    if (events.isNullOrEmpty()) return null
    var lo = 0
    var hi = events.size
    while (lo < hi) {
        val mid = (lo + hi) ushr 1
        if (events[mid].timestampMs < timestampMs) lo = mid + 1 else hi = mid
    }
    var best: VideoTelemetryEvent? = null
    var bestDist = Long.MAX_VALUE
    if (lo < events.size) {
        val d = abs(events[lo].timestampMs - timestampMs)
        if (d <= maxDeltaMs) {
            best = events[lo]
            bestDist = d
        }
    }
    if (lo > 0) {
        val d = abs(events[lo - 1].timestampMs - timestampMs)
        if (d <= maxDeltaMs && d < bestDist) {
            best = events[lo - 1]
        }
    }
    return best
}

private fun findNearestMarker(
    markers: List<StudioTimelineMarker>,
    timestampMs: Long,
    maxDeltaMs: Long
): StudioTimelineMarker? {
    if (markers.isEmpty()) return null
    var lo = 0
    var hi = markers.size
    while (lo < hi) {
        val mid = (lo + hi) ushr 1
        if (markers[mid].timestampMs < timestampMs) lo = mid + 1 else hi = mid
    }
    var best: StudioTimelineMarker? = null
    var bestDist = Long.MAX_VALUE
    if (lo < markers.size) {
        val d = abs(markers[lo].timestampMs - timestampMs)
        if (d <= maxDeltaMs) {
            best = markers[lo]
            bestDist = d
        }
    }
    if (lo > 0) {
        val d = abs(markers[lo - 1].timestampMs - timestampMs)
        if (d <= maxDeltaMs && d < bestDist) {
            best = markers[lo - 1]
        }
    }
    return best
}

private fun resolveCadenceRpm(
    events: List<VideoTelemetryEvent>?,
    timestampMs: Long,
    fallbackAvgRpm: Int
): Float {
    val near = findNearestEvent(events, timestampMs, maxDeltaMs = 1_500L)
    val rpm = near?.currentRpm ?: fallbackAvgRpm
    return rpm.coerceIn(0, 600).toFloat()
}

private fun computeDeterministicRopeThetaRad(
    timestampMs: Long,
    cadenceRpm: Float,
    passes: LongArray?,
    events: List<VideoTelemetryEvent>?
): Float {
    val omega = (cadenceRpm.coerceIn(30f, 600f) / 60f) * TWO_PI_F
    var anchorMs = 0L
    if (passes != null && passes.isNotEmpty()) {
        var lo = 0
        var hi = passes.size
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (passes[mid] < timestampMs) lo = mid + 1 else hi = mid
        }
        anchorMs = when {
            lo == 0 -> passes[0]
            lo >= passes.size -> passes[passes.size - 1]
            timestampMs - passes[lo - 1] <= passes[lo] - timestampMs -> passes[lo - 1]
            else -> passes[lo]
        }
    } else if (!events.isNullOrEmpty()) {
        val near = findNearestEvent(events, timestampMs, maxDeltaMs = 30_000L)
        if (near != null) anchorMs = near.timestampMs
    }
    val dtSec = (timestampMs - anchorMs) / 1000f
    var theta = (HALF_PI_F + dtSec * omega) % TWO_PI_F
    if (theta < 0f) theta += TWO_PI_F
    return theta
}

@Composable
private fun StudioPoseOverlayCanvas(
    displayTimeMsProvider: () -> Long,
    poseFrames: List<PoseFrame>,
    timelineMarkers: List<StudioTimelineMarker>,
    result: VideoAnalysisResult?,
    skeletonRenderer: SkeletonStyleRenderer,
    ropePhaseSolver: RopePhaseKalmanSolver,
    poseDestRect: RectF,
    poseBracketIndices: IntArray,
    videoClipTransform: FloatArray,
    showVideoLayer: Boolean,
    isPlaying: Boolean,
    selectedSkeletonStyle: SkeletonStyle,
    selectedSignatureGender: SignatureGender,
    avatarOpacity: Float,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier) {
        val tMs = displayTimeMsProvider()
        val nearMarker = findNearestMarker(timelineMarkers, tMs, maxDeltaMs = 140L)
        val nearEvent = findNearestEvent(result?.telemetryEvents, tMs, maxDeltaMs = 120L)
        val nearRopePass = hasPassNearMs(result?.visualPassTimestampsMs, tMs, windowMs = 85L)
        val isTripAlert = nearMarker?.type == TimelineMarkerType.TRIP
        val isAirborneNow = nearEvent != null || nearRopePass
        val poseFadeAlpha = resolveBracketingPoseFrames(
            poseFrames = poseFrames,
            timestampMs = tMs,
            outIndices = poseBracketIndices
        )
        if (poseFadeAlpha <= 0.01f || poseBracketIndices[0] < 0 || poseBracketIndices[1] < 0) {
            skeletonRenderer.reset()
            return@Canvas
        }
        val frameA = poseFrames[poseBracketIndices[0]]
        val frameB = poseFrames[poseBracketIndices[1]]
        poseDestRect.set(0f, 0f, size.width, size.height)

        val cadenceRpm = resolveCadenceRpm(
            events = result?.telemetryEvents,
            timestampMs = tMs,
            fallbackAvgRpm = result?.averageRpm ?: 0
        )
        // Only draw synthetic 3D rope arc in Skeleton-only mode (real video already shows the real rope)
        // and strictly while an active jump or rope-pass is within +-950ms (no ghost rope when idle).
        val activeEvents = result?.telemetryEvents
        val activePasses = result?.visualPassTimestampsMs
        val drawRope = !showVideoLayer && (
            isAirborneNow ||
                findNearestEvent(activeEvents, tMs, 950L) != null ||
                hasPassNearMs(activePasses, tMs, 950L)
            )
        val thetaRad = if (drawRope) {
            if (isPlaying && ropePhaseSolver.omegaRadPerSec > 0.1f) {
                ropePhaseSolver.thetaRad
            } else {
                computeDeterministicRopeThetaRad(
                    timestampMs = tMs,
                    cadenceRpm = if (cadenceRpm > 0f) cadenceRpm else 120f,
                    passes = activePasses,
                    events = activeEvents
                )
            }
        } else {
            0f
        }

        val hasVideoBounds = SkeletonCoordinateMapper.computeTransform(
            imageWidth = frameA.imageWidth,
            imageHeight = frameA.imageHeight,
            destLeft = 0f,
            destTop = 0f,
            destWidth = size.width,
            destHeight = size.height,
            fitCenter = true,
            outTransform = videoClipTransform
        )

        drawIntoCanvas { composeCanvas ->
            val nativeCanvas = composeCanvas.nativeCanvas
            val savedLayer = if (hasVideoBounds) {
                val s = nativeCanvas.save()
                val ox = videoClipTransform[SkeletonCoordinateMapper.IDX_OFFSET_X]
                val oy = videoClipTransform[SkeletonCoordinateMapper.IDX_OFFSET_Y]
                val sw = videoClipTransform[SkeletonCoordinateMapper.IDX_SCALED_WIDTH]
                val sh = videoClipTransform[SkeletonCoordinateMapper.IDX_SCALED_HEIGHT]
                nativeCanvas.clipRect(ox, oy, ox + sw, oy + sh)
                s
            } else {
                -1
            }
            try {
                if (drawRope) {
                    skeletonRenderer.drawRopePhaseArc(
                        canvas = nativeCanvas,
                        width = size.width,
                        height = size.height,
                        frame = frameA,
                        thetaRad = thetaRad,
                        projection = RopeArcProjection.FRONT,
                        mirrorX = false,
                        fitCenter = true,
                        depthPass = -1
                    )
                }
                skeletonRenderer.drawInterpolated(
                    canvas = nativeCanvas,
                    frameA = frameA,
                    frameB = frameB,
                    timestampMs = tMs,
                    destRect = poseDestRect,
                    style = selectedSkeletonStyle,
                    isAirborne = isAirborneNow,
                    fitCenter = true,
                    isLiveFrontCamera = false,
                    isAsymmetryOrTripAlert = isTripAlert,
                    hologramOpacity = avatarOpacity,
                    signatureGender = selectedSignatureGender,
                    fadeAlpha = poseFadeAlpha
                )
                if (drawRope) {
                    skeletonRenderer.drawRopePhaseArc(
                        canvas = nativeCanvas,
                        width = size.width,
                        height = size.height,
                        frame = frameA,
                        thetaRad = thetaRad,
                        projection = RopeArcProjection.FRONT,
                        mirrorX = false,
                        fitCenter = true,
                        depthPass = 1
                    )
                }
            } finally {
                if (savedLayer >= 0) {
                    nativeCanvas.restoreToCount(savedLayer)
                }
            }
        }
    }
}

@Composable
private fun StudioTimestampAndBadgeOverlay(
    displayTimeMsProvider: () -> Long,
    isPlaying: Boolean,
    durationMs: Long,
    result: VideoAnalysisResult?,
    timelineMarkers: List<StudioTimelineMarker>,
    modifier: Modifier = Modifier
) {
    val currentTimeProvider by rememberUpdatedState(displayTimeMsProvider)
    val currentIsPlaying by rememberUpdatedState(isPlaying)
    val quantizedTimeMs by remember {
        derivedStateOf {
            val rawMs = currentTimeProvider()
            if (currentIsPlaying) (rawMs / 50L) * 50L else rawMs
        }
    }
    val currentTimeMs = quantizedTimeMs
    val nearEvent = findNearestEvent(result?.telemetryEvents, currentTimeMs, maxDeltaMs = 120L)
    val nearMarker = findNearestMarker(timelineMarkers, currentTimeMs, maxDeltaMs = 140L)
    val pillColor = when (nearMarker?.type) {
        TimelineMarkerType.TRIP -> TripMarkerCoral
        TimelineMarkerType.TRICK -> TrickMarkerGold
        null -> IceMint
    }
    val badgeText = buildString {
        if (nearEvent != null) append("#${nearEvent.jumpNumber}")
        if (nearMarker != null) {
            if (isNotEmpty()) append(" • ")
            append(nearMarker.label)
        }
    }
    Column(
        verticalArrangement = Arrangement.spacedBy(4.dp),
        modifier = modifier
    ) {
        Surface(
            shape = CircleShape,
            color = DeepMidnight.copy(alpha = 0.82f),
            border = BorderStroke(1.dp, IceMint.copy(alpha = 0.5f))
        ) {
            Text(
                text = String.format(
                    Locale.US,
                    "%05.2fs / %.1fs",
                    currentTimeMs / 1000.0,
                    durationMs / 1000.0
                ),
                color = IceMint,
                style = TextStyle(
                    fontFamily = FontFamily.Monospace,
                    fontFeatureSettings = "tnum",
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold
                ),
                maxLines = 1,
                softWrap = false,
                modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
            )
        }
        if (badgeText.isNotEmpty()) {
            Surface(
                shape = CircleShape,
                color = DeepMidnight.copy(alpha = 0.82f),
                border = BorderStroke(
                    1.dp,
                    when (nearMarker?.type) {
                        TimelineMarkerType.TRIP -> TripMarkerCoral.copy(alpha = 0.8f)
                        TimelineMarkerType.TRICK -> TrickMarkerGold.copy(alpha = 0.8f)
                        null -> IceMint.copy(alpha = 0.5f)
                    }
                )
            ) {
                Text(
                    text = badgeText,
                    color = pillColor,
                    style = TextStyle(
                        fontFeatureSettings = "tnum",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold
                    ),
                    maxLines = 1,
                    softWrap = false,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                )
            }
        }
    }
}

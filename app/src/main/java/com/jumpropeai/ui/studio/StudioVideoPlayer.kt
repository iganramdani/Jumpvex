package com.jumpropeai.ui.studio

import android.graphics.SurfaceTexture
import android.media.MediaPlayer
import android.media.PlaybackParams
import android.net.Uri
import android.os.Build
import android.view.HapticFeedbackConstants
import android.view.Surface
import android.view.TextureView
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
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.KeyboardArrowDown
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PlayArrow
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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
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
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ui.components.PoseOverlay
import com.jumpropeai.ui.shared.SkeletonCoordinateMapper
import com.jumpropeai.ui.shared.SignatureGender
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.shared.StudioPoseRenderMode
import com.jumpropeai.ui.shared.findNearestPoseFrame
import com.jumpropeai.ui.theme.DeepMidnight
import com.jumpropeai.ui.theme.IceMint
import com.jumpropeai.ui.theme.IceMintSoft
import com.jumpropeai.ui.theme.MidnightBorder
import com.jumpropeai.ui.theme.MidnightElevated
import com.jumpropeai.ui.theme.MidnightSurface
import com.jumpropeai.ui.theme.TextPrimary
import com.jumpropeai.ui.theme.TextSecondary
import com.jumpropeai.video.VideoAnalysisResult
import kotlinx.coroutines.delay
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max

private val TripMarkerCoral = Color(0xFFFB7185)
private val TrickMarkerGold = Color(0xFFF59E0B)

/**
 * Jumpvex v19 ([UI-08]) — Fit-Inside Pillarbox Video Studio Player with Frame-Step VAR,
 * Trip/Trick Timeline Markers + Haptic Tick, Bot-gated Avatar Skin Bar, & Playback Sub-Tab Callback.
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
    val view = LocalView.current
    val haptics = LocalHapticFeedback.current
    var mediaPlayer by remember(sourceUri) { mutableStateOf<MediaPlayer?>(null) }
    var activeSurface by remember(sourceUri) { mutableStateOf<Surface?>(null) }
    var isPrepared by remember(sourceUri) { mutableStateOf(false) }
    var isPlaying by remember(sourceUri) { mutableStateOf(false) }

    LaunchedEffect(forcePause, mediaPlayer) {
        if (forcePause) {
            val mp = mediaPlayer
            if (mp != null) {
                runCatching { if (mp.isPlaying) mp.pause() }
            }
            if (isPlaying) {
                isPlaying = false
                onPlaybackStateChanged(false)
            }
        }
    }
    var playbackSpeed by remember { mutableFloatStateOf(0.5f) }
    var speedMenuExpanded by remember { mutableStateOf(false) }
    var isExpandedPlayer by remember { mutableStateOf(false) }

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

    fun triggerTickHaptic() {
        view.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
    }

    fun pauseIfPlaying() {
        if (isPlaying) {
            runCatching { mediaPlayer?.pause() }
            isPlaying = false
        }
    }

    fun stepFrame(deltaFrames: Int) {
        pauseIfPlaying()
        val next = StudioErgonomics.stepFrameTimestampMs(
            currentMs = scrubTimeMs,
            durationMs = durationMs,
            deltaFrames = deltaFrames,
            frameStepMs = frameStepMs
        )
        triggerTickHaptic()
        onScrubTimeChanged(next)
        if (isPrepared) mediaPlayer?.seekToSafe(next)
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

    DisposableEffect(sourceUri) {
        onDispose {
            onPlaybackStateChanged(false)
            isPrepared = false
            runCatching { mediaPlayer?.stop() }
            runCatching { mediaPlayer?.release() }
            mediaPlayer = null
            runCatching { activeSurface?.release() }
            activeSurface = null
        }
    }

    LaunchedEffect(isPlaying, isPrepared, mediaPlayer) {
        while (isPlaying && isPrepared && mediaPlayer != null) {
            val pos = runCatching { mediaPlayer?.currentPosition?.toLong() ?: currentScrubTimeState }
                .getOrDefault(currentScrubTimeState)
                .coerceIn(0L, max(1L, durationMs))
            if (pos != currentScrubTimeState) {
                currentOnScrubChanged(pos)
            }
            delay(66L)
        }
    }

    val activePose = remember(poseFrames, scrubTimeMs) {
        findNearestPoseFrame(poseFrames, scrubTimeMs, maxDeltaMs = 180L)
    }
    val nearRopePass = remember(result, scrubTimeMs) {
        val passes = result?.visualPassTimestampsMs ?: LongArray(0)
        passes.any { abs(it - scrubTimeMs) <= 85L }
    }
    val nearEvent = remember(result, scrubTimeMs) {
        result?.telemetryEvents?.firstOrNull { abs(it.timestampMs - scrubTimeMs) <= 120L }
    }
    val nearMarker = remember(timelineMarkers, scrubTimeMs) {
        timelineMarkers.firstOrNull { abs(it.timestampMs - scrubTimeMs) <= 140L }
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

                // Single Aspect-Locked Box wrapping both TextureView and PoseOverlay
                Box(
                    modifier = Modifier
                        .width(fitW)
                        .height(fitH)
                        .background(Color.Black)
                ) {
                    key(sourceUri) {
                    AndroidView(
                        factory = { ctx ->
                            TextureView(ctx).apply {
                                surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                                    override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) {
                                        isPrepared = false
                                        runCatching { mediaPlayer?.stop() }
                                        runCatching { mediaPlayer?.release() }
                                        mediaPlayer = null
                                        runCatching { activeSurface?.release() }
                                        activeSurface = null

                                        var surf: Surface? = null
                                        var mp: MediaPlayer? = null
                                        try {
                                            surf = Surface(st)
                                            mp = MediaPlayer()
                                            mp.setDataSource(context, sourceUri)
                                            mp.setSurface(surf)
                                            mp.isLooping = true
                                            mp.setOnErrorListener { _, _, _ ->
                                                isPrepared = false
                                                isPlaying = false
                                                onPlaybackStateChanged(false)
                                                true
                                            }
                                            mp.setOnPreparedListener { preparedMp ->
                                                if (mediaPlayer !== preparedMp) return@setOnPreparedListener
                                                isPrepared = true
                                                preparedMp.seekToSafe(currentScrubTimeState)
                                            }
                                            activeSurface = surf
                                            mediaPlayer = mp
                                            mp.prepareAsync()
                                        } catch (_: Exception) {
                                            isPrepared = false
                                            if (mediaPlayer === mp) mediaPlayer = null
                                            if (activeSurface === surf) activeSurface = null
                                            runCatching { mp?.release() }
                                            runCatching { surf?.release() }
                                        }
                                    }

                                    override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) = Unit

                                    override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean {
                                        isPrepared = false
                                        isPlaying = false
                                        onPlaybackStateChanged(false)
                                        runCatching { mediaPlayer?.release() }
                                        mediaPlayer = null
                                        runCatching { activeSurface?.release() }
                                        activeSurface = null
                                        return true
                                    }

                                    override fun onSurfaceTextureUpdated(st: SurfaceTexture) = Unit
                                }
                            }
                        },
                        update = {
                            val mp = mediaPlayer
                            if (mp != null && isPrepared && !isPlaying) {
                                val currentPos = runCatching { mp.currentPosition.toLong() }.getOrNull() ?: return@AndroidView
                                val diff = abs(currentPos - scrubTimeMs)
                                if (diff >= 25L) {
                                    mp.seekToSafe(scrubTimeMs)
                                }
                            }
                        },
                        modifier = Modifier
                            .fillMaxSize()
                            .alpha(if (showVideoLayer) 1f else 0f)
                    )
                    }

                    if (showPoseLayer) {
                        key(sourceUri) {
                            PoseOverlay(
                                poseFrame = activePose,
                                isAirborne = nearEvent != null || nearRopePass,
                                fitCenter = true,
                                skeletonStyle = selectedSkeletonStyle,
                                signatureGender = selectedSignatureGender,
                                isLiveFrontCamera = false,
                                isAsymmetryOrTripAlert = nearMarker?.type == TimelineMarkerType.TRIP,
                                hologramOpacity = if (poseRenderMode == StudioPoseRenderMode.SKELETON_ONLY) {
                                    1.0f
                                } else {
                                    SkeletonCoordinateMapper.HOLOGRAM_AVATAR_OPACITY
                                },
                                modifier = Modifier.fillMaxSize()
                            )
                        }
                    }
                }

                // Top-left tabular fixed-width timestamp pill + separate jump/trick badge (zero horizontal jitter)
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
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(6.dp)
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
                                scrubTimeMs / 1000.0,
                                durationMs / 1000.0
                            ),
                            color = IceMint,
                            style = TextStyle(
                                fontFamily = FontFamily.Monospace,
                                fontFeatureSettings = "tnum",
                                fontSize = 11.sp,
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
                                    fontSize = 11.sp,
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

                // Top-right Expand/Compact pill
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

            // Interactive VAR Timeline with Trip & Trick Markers + Haptic Tick on Marker Crossing
            val tripTrianglePath = remember { Path() }
            var dragPrevMs by remember { mutableLongStateOf(0L) }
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
                            .height(28.dp)
                            .pointerInput(sourceUri, durationMs) {
                                detectTapGestures { offset ->
                                    if (durationMs <= 0L) return@detectTapGestures
                                    pauseIfPlaying()
                                    val frac = (offset.x / size.width.coerceAtLeast(1)).coerceIn(0f, 1f)
                                    val nextMs = (frac * durationMs).toLong().coerceIn(0L, durationMs)
                                    val prevMs = currentScrubTimeState
                                    val tappedNear = currentMarkersState.firstOrNull {
                                        abs(it.timestampMs - nextMs) <= 180L
                                    }
                                    val targetMs = tappedNear?.timestampMs ?: nextMs
                                    if (tappedNear != null || StudioErgonomics.findCrossedMarker(prevMs, targetMs, currentMarkersState) != null) {
                                        triggerTickHaptic()
                                    }
                                    currentOnScrubChanged(targetMs)
                                    if (isPrepared) mediaPlayer?.seekToSafe(targetMs)
                                }
                            }
                            .pointerInput(sourceUri, durationMs) {
                                detectHorizontalDragGestures(
                                    onDragStart = {
                                        pauseIfPlaying()
                                        dragPrevMs = currentScrubTimeState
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
                                        currentOnScrubChanged(nextMs)
                                    }
                                )
                            }
                    ) {
                        val w = size.width
                        val h = size.height
                        if (w <= 12f || h <= 0f) return@Canvas
                        val trackH = 6f
                        val trackTop = (h - trackH) * 0.5f
                        val progressFrac = if (durationMs > 0L) {
                            (scrubTimeMs.toFloat() / durationMs.toFloat()).coerceIn(0f, 1f)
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

                        // Trip (Coral triangle) & Trick (Gold dot) markers
                        for (marker in timelineMarkers) {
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

                    if (timelineMarkers.isNotEmpty()) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            val tripCount = timelineMarkers.count { it.type == TimelineMarkerType.TRIP }
                            val trickCount = timelineMarkers.count { it.type == TimelineMarkerType.TRICK }
                            Text(
                                text = "● $trickCount Tricks  ▲ $tripCount Trips",
                                color = TextSecondary,
                                fontSize = 10.sp,
                                maxLines = 1,
                                softWrap = false
                            )
                            Text(
                                text = "${frameStepMs}ms/frame",
                                color = IceMint.copy(alpha = 0.85f),
                                fontSize = 10.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                softWrap = false
                            )
                        }
                    }
                }
            }

            Spacer(Modifier.height(6.dp))

            // Row 1: [-1 Frame], Play/Pause, [+1 Frame], & Speed Dropdown (>= 48dp touch height)
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(5.dp)
                ) {
                    Surface(
                        onClick = { stepFrame(-1) },
                        shape = RoundedCornerShape(10.dp),
                        color = MidnightElevated,
                        border = BorderStroke(1.dp, MidnightBorder),
                        modifier = Modifier.defaultMinSize(minHeight = 40.dp)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(2.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.SkipPrevious,
                                contentDescription = "-1 Frame",
                                tint = TextPrimary,
                                modifier = Modifier.size(16.dp)
                            )
                            Text(
                                text = "-1 Frame",
                                color = TextPrimary,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.Bold,
                                maxLines = 1,
                                softWrap = false
                            )
                        }
                    }

                    Surface(
                        onClick = {
                            val mp = mediaPlayer ?: return@Surface
                            if (!isPrepared) return@Surface
                            triggerTickHaptic()
                            if (isPlaying) {
                                runCatching { mp.pause() }
                                isPlaying = false
                            } else {
                                applySpeedSafe(mp, playbackSpeed)
                                runCatching { mp.start() }
                                isPlaying = true
                            }
                        },
                        shape = CircleShape,
                        color = IceMint,
                        modifier = Modifier.size(42.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = if (isPlaying) Icons.Rounded.Pause else Icons.Rounded.PlayArrow,
                                contentDescription = if (isPlaying) "Pause" else "Play",
                                tint = DeepMidnight,
                                modifier = Modifier.size(24.dp)
                            )
                        }
                    }

                    Surface(
                        onClick = { stepFrame(1) },
                        shape = RoundedCornerShape(10.dp),
                        color = MidnightElevated,
                        border = BorderStroke(1.dp, MidnightBorder),
                        modifier = Modifier.defaultMinSize(minHeight = 40.dp)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(2.dp)
                        ) {
                            Text(
                                text = "+1 Frame",
                                color = TextPrimary,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.Bold,
                                maxLines = 1,
                                softWrap = false
                            )
                            Icon(
                                imageVector = Icons.Rounded.SkipNext,
                                contentDescription = "+1 Frame",
                                tint = TextPrimary,
                                modifier = Modifier.size(16.dp)
                            )
                        }
                    }
                }

                // 1-Button Speed Dropdown (0.25x, 0.5x, 0.75x, 1.0x)
                Box {
                    Surface(
                        onClick = { speedMenuExpanded = true },
                        shape = RoundedCornerShape(10.dp),
                        color = MidnightElevated,
                        border = BorderStroke(1.dp, IceMint.copy(alpha = 0.5f)),
                        modifier = Modifier.defaultMinSize(minHeight = 40.dp)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = formatSpeedLabel(playbackSpeed),
                                color = IceMint,
                                fontSize = 11.5.sp,
                                fontWeight = FontWeight.Bold,
                                maxLines = 1,
                                softWrap = false
                            )
                            Icon(
                                imageVector = Icons.Rounded.KeyboardArrowDown,
                                contentDescription = null,
                                tint = IceMint,
                                modifier = Modifier.size(14.dp)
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
                                        fontWeight = if (playbackSpeed == spd) FontWeight.Bold else FontWeight.Normal,
                                        color = if (playbackSpeed == spd) IceMint else TextPrimary
                                    )
                                },
                                onClick = {
                                    speedMenuExpanded = false
                                    playbackSpeed = spd
                                    if (isPlaying && isPrepared) {
                                        mediaPlayer?.let { applySpeedSafe(it, spd) }
                                    }
                                }
                            )
                        }
                    }
                }
            }

            Spacer(Modifier.height(6.dp))

            // Row 2: 3-Mode Pose Toggle (Video | Skeleton | Both) + Bot Toggle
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
                        shape = RoundedCornerShape(10.dp),
                        color = if (selected) IceMint else MidnightElevated,
                        border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                        modifier = Modifier
                            .weight(1f)
                            .defaultMinSize(minHeight = 38.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 6.dp, vertical = 4.dp)) {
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
                    shape = RoundedCornerShape(10.dp),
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
                    modifier = Modifier.defaultMinSize(minHeight = 38.dp)
                ) {
                    Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp)) {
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

private fun MediaPlayer.seekToSafe(timeMs: Long) {
    runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            seekTo(timeMs, MediaPlayer.SEEK_CLOSEST)
        } else {
            seekTo(timeMs.toInt())
        }
    }
}

private fun applySpeedSafe(mp: MediaPlayer, speed: Float) {
    runCatching {
        val params: PlaybackParams = mp.playbackParams ?: PlaybackParams()
        params.speed = speed.coerceIn(0.25f, 2.0f)
        mp.playbackParams = params
    }
}

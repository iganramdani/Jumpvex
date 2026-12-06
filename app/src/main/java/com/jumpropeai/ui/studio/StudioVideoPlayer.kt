package com.jumpropeai.ui.studio

import android.graphics.SurfaceTexture
import android.media.MediaPlayer
import android.media.PlaybackParams
import android.net.Uri
import android.os.Build
import android.view.Surface
import android.view.TextureView
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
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
import androidx.compose.material3.IconButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.min
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ui.components.PoseOverlay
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

/**
 * Jumpvex v8.2 — Fit-Inside Pillarbox Video Studio Player.
 *
 * - Locks both [TextureView] and [PoseOverlay] inside a single [BoxWithConstraints] fitted
 *   box computed from the video's upright aspect ratio (`fitW = min(maxW, maxH * aspect)`),
 *   preventing horizontal stretching on `9:16` portrait and width overflow on `16:9` landscape.
 * - Explicitly releases the native [Surface] in `onSurfaceTextureDestroyed`.
 * - 1-button playback speed dropdown (`0.25x`, `0.5x`, `0.75x`, `1.0x`; `0.2x` removed).
 * - 3-mode pose toggle (`Video`, `Skeleton`, `Both`) + 5-style skeleton selector bar.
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
    poseRenderMode: StudioPoseRenderMode = StudioPoseRenderMode.VIDEO_AND_POSE,
    onSelectPoseRenderMode: (StudioPoseRenderMode) -> Unit = {},
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val haptics = LocalHapticFeedback.current
    var mediaPlayer by remember(sourceUri) { mutableStateOf<MediaPlayer?>(null) }
    var activeSurface by remember(sourceUri) { mutableStateOf<Surface?>(null) }
    var isPrepared by remember(sourceUri) { mutableStateOf(false) }
    var isPlaying by remember(sourceUri) { mutableStateOf(false) }
    var playbackSpeed by remember { mutableFloatStateOf(0.5f) }
    var speedMenuExpanded by remember { mutableStateOf(false) }
    var isExpandedPlayer by remember { mutableStateOf(false) }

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

    DisposableEffect(sourceUri) {
        onDispose {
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
            val pos = runCatching { mediaPlayer?.currentPosition?.toLong() ?: scrubTimeMs }.getOrDefault(scrubTimeMs)
            onScrubTimeChanged(pos.coerceIn(0L, max(1L, durationMs)))
            delay(33L)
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

    val showVideoLayer = poseRenderMode != StudioPoseRenderMode.SKELETON_ONLY
    val showPoseLayer = poseRenderMode != StudioPoseRenderMode.VIDEO_ONLY

    Surface(
        shape = RoundedCornerShape(18.dp),
        color = MidnightSurface,
        border = BorderStroke(1.dp, MidnightBorder),
        modifier = modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(8.dp)) {
            val containerHeight = if (isPortrait) {
                if (isExpandedPlayer) 340.dp else 264.dp
            } else {
                if (isExpandedPlayer) 268.dp else 204.dp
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
                    AndroidView(
                        factory = { ctx ->
                            TextureView(ctx).apply {
                                surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                                    override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) {
                                        runCatching {
                                            val surf = Surface(st)
                                            activeSurface = surf
                                            val mp = MediaPlayer()
                                            mp.setDataSource(context, sourceUri)
                                            mp.setSurface(surf)
                                            mp.isLooping = true
                                            mp.setOnPreparedListener { preparedMp ->
                                                isPrepared = true
                                                preparedMp.seekToSafe(scrubTimeMs)
                                            }
                                            mp.prepareAsync()
                                            mediaPlayer = mp
                                        }
                                    }

                                    override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) = Unit

                                    override fun onSurfaceTextureDestroyed(st: SurfaceTexture): Boolean {
                                        isPrepared = false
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
                                val diff = abs(mp.currentPosition.toLong() - scrubTimeMs)
                                if (diff >= 25L) {
                                    mp.seekToSafe(scrubTimeMs)
                                }
                            }
                        },
                        modifier = Modifier
                            .fillMaxSize()
                            .alpha(if (showVideoLayer) 1f else 0f)
                    )

                    if (showPoseLayer && activePose != null) {
                        PoseOverlay(
                            poseFrame = activePose,
                            isAirborne = nearEvent != null || nearRopePass,
                            fitCenter = true,
                            skeletonStyle = selectedSkeletonStyle,
                            isLiveFrontCamera = false,
                            modifier = Modifier.fillMaxSize()
                        )
                    }
                }

                // Top-left live timestamp + Jump # pill
                Surface(
                    shape = CircleShape,
                    color = DeepMidnight.copy(alpha = 0.80f),
                    border = BorderStroke(1.dp, IceMint.copy(alpha = 0.5f)),
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(6.dp)
                ) {
                    val jumpTag = nearEvent?.let { " • #${it.jumpNumber}" } ?: ""
                    Text(
                        text = String.format(Locale.US, "%.2fs / %.1fs%s", scrubTimeMs / 1000.0, durationMs / 1000.0, jumpTag),
                        color = IceMint,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                    )
                }

                // Top-right Expand/Compact pill
                Surface(
                    onClick = {
                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        isExpandedPlayer = !isExpandedPlayer
                    },
                    shape = CircleShape,
                    color = DeepMidnight.copy(alpha = 0.80f),
                    border = BorderStroke(1.dp, MidnightBorder),
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(6.dp)
                ) {
                    Text(
                        text = if (isExpandedPlayer) "Compact" else "Expand",
                        color = TextPrimary,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false,
                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp)
                    )
                }
            }

            Spacer(Modifier.height(7.dp))

            // Row 1: Play/Pause, ±1 Frame Step, 1-Button Speed Dropdown, and 3-Mode Pose Toggle
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(2.dp)
                ) {
                    IconButton(
                        onClick = {
                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            val next = (scrubTimeMs - 33L).coerceAtLeast(0L)
                            onScrubTimeChanged(next)
                            if (isPrepared) mediaPlayer?.seekToSafe(next)
                        },
                        modifier = Modifier.size(36.dp)
                    ) {
                        Icon(Icons.Rounded.SkipPrevious, contentDescription = "-1 Frame", tint = TextPrimary, modifier = Modifier.size(20.dp))
                    }

                    Surface(
                        onClick = {
                            val mp = mediaPlayer ?: return@Surface
                            if (!isPrepared) return@Surface
                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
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
                        modifier = Modifier.size(38.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = if (isPlaying) Icons.Rounded.Pause else Icons.Rounded.PlayArrow,
                                contentDescription = if (isPlaying) "Pause" else "Play",
                                tint = DeepMidnight,
                                modifier = Modifier.size(22.dp)
                            )
                        }
                    }

                    IconButton(
                        onClick = {
                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            val next = (scrubTimeMs + 33L).coerceAtMost(max(1L, durationMs))
                            onScrubTimeChanged(next)
                            if (isPrepared) mediaPlayer?.seekToSafe(next)
                        },
                        modifier = Modifier.size(36.dp)
                    ) {
                        Icon(Icons.Rounded.SkipNext, contentDescription = "+1 Frame", tint = TextPrimary, modifier = Modifier.size(20.dp))
                    }

                    // 1-Button Speed Dropdown (0.25x, 0.5x, 0.75x, 1.0x — 0.2x removed)
                    Box {
                        Surface(
                            onClick = { speedMenuExpanded = true },
                            shape = RoundedCornerShape(10.dp),
                            color = MidnightElevated,
                            border = BorderStroke(1.dp, IceMint.copy(alpha = 0.5f)),
                            modifier = Modifier.defaultMinSize(minHeight = 36.dp)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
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
                                Icon(Icons.Rounded.KeyboardArrowDown, contentDescription = null, tint = IceMint, modifier = Modifier.size(14.dp))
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

                // 3-Mode Pose Toggle: Video | Skeleton | Both
                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    StudioPoseRenderMode.entries.forEach { mode ->
                        val selected = poseRenderMode == mode
                        Surface(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onSelectPoseRenderMode(mode)
                            },
                            shape = RoundedCornerShape(10.dp),
                            color = if (selected) IceMint else MidnightElevated,
                            border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                            modifier = Modifier.defaultMinSize(minHeight = 34.dp)
                        ) {
                            Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 8.dp, vertical = 5.dp)) {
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
                }
            }

            // Row 2: Scrollable 8-Style Skeleton & Character Selector Bar (shown when pose layer is active)
            if (showPoseLayer) {
                Spacer(Modifier.height(6.dp))
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(5.dp)
                ) {
                    SkeletonStyle.entries.forEach { style ->
                        val selected = selectedSkeletonStyle == style
                        Surface(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onSelectSkeletonStyle(style)
                            },
                            shape = RoundedCornerShape(10.dp),
                            color = if (selected) IceMintSoft else DeepMidnight,
                            border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                            modifier = Modifier.defaultMinSize(minHeight = 32.dp)
                        ) {
                            Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)) {
                                Text(
                                    text = style.label,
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

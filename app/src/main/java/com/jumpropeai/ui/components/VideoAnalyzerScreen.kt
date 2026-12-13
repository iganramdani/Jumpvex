package com.jumpropeai.ui.components

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowForward
import androidx.compose.material.icons.automirrored.rounded.DirectionsRun
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Bolt
import androidx.compose.material.icons.rounded.BugReport
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentCut
import androidx.compose.material.icons.rounded.FolderZip
import androidx.compose.material.icons.rounded.LocalFireDepartment
import androidx.compose.material.icons.rounded.MoreVert
import androidx.compose.material.icons.rounded.Movie
import androidx.compose.material.icons.rounded.MusicNote
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.Speed
import androidx.compose.material.icons.rounded.UploadFile
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.jumpropeai.ai.KineticMove
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.debug.CorrectionLabel
import com.jumpropeai.share.VideoWatermarkExporter
import com.jumpropeai.ui.shared.SignatureGender
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.shared.StudioPoseRenderMode
import com.jumpropeai.ui.studio.StudioErgonomics
import com.jumpropeai.ui.studio.StudioResultSubTab
import com.jumpropeai.ui.theme.DangerSoft
import com.jumpropeai.ui.theme.DeepMidnight
import com.jumpropeai.ui.theme.IceMint
import com.jumpropeai.ui.theme.IceMintSoft
import com.jumpropeai.ui.theme.MidnightBorder
import com.jumpropeai.ui.theme.MidnightElevated
import com.jumpropeai.ui.theme.MidnightSurface
import com.jumpropeai.ui.theme.TextPrimary
import com.jumpropeai.ui.theme.TextSecondary
import com.jumpropeai.video.StudioPrecisionTier
import com.jumpropeai.video.VideoAnalysisProgress
import com.jumpropeai.video.VideoAnalysisResult
import com.jumpropeai.video.VideoStudioMode
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

/**
 * Jumpvex v19 ([UI-08]) — High-Usability Video Studio with fit-inside pillarbox player,
 * 5 zero-GC skeleton styles, upgraded telemetry graphs, and compact Overview & Logs.
 */
@Composable
fun VideoAnalyzerScreen(
    isAnalyzing: Boolean,
    isShuffleMode: Boolean,
    onToggleShuffleMode: () -> Unit,
    studioMode: VideoStudioMode = if (isShuffleMode) VideoStudioMode.SHUFFLE_FOOTWORK else VideoStudioMode.AUTO_HYBRID,
    onSelectStudioMode: (VideoStudioMode) -> Unit = { _ -> onToggleShuffleMode() },
    precisionTier: StudioPrecisionTier = StudioPrecisionTier.HEAVY_VAR,
    onTogglePrecisionTier: () -> Unit = {},
    onCancelAnalysis: () -> Unit = {},
    onShareDebugLogs: () -> Unit = {},
    onExportActiveLearningFix: (centerTimestampMs: Long, label: CorrectionLabel, userConsentConfirmed: Boolean) -> Unit = { _, _, _ -> },
    selectedSkeletonStyle: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME,
    onSelectSkeletonStyle: (SkeletonStyle) -> Unit = {},
    selectedSignatureGender: SignatureGender = SignatureGender.AUTO,
    onSelectSignatureGender: (SignatureGender) -> Unit = {},
    poseRenderMode: StudioPoseRenderMode = StudioPoseRenderMode.VIDEO_AND_POSE,
    onSelectPoseRenderMode: (StudioPoseRenderMode) -> Unit = {},
    progress: VideoAnalysisProgress?,
    result: VideoAnalysisResult?,
    errorMessage: String?,
    onPickVideo: () -> Unit,
    onShareResult: (VideoAnalysisResult) -> Unit,
    onSaveResultToHistory: (VideoAnalysisResult) -> Unit,
    onClose: () -> Unit,
    queueIndex: Int = 0,
    queueTotal: Int = 0,
    batchResults: List<VideoAnalysisResult> = emptyList(),
    pausePlayback: Boolean = false,
    trimExportToActiveSet: Boolean = false,
    onToggleTrimExportToActiveSet: (Boolean) -> Unit = {},
    modifier: Modifier = Modifier
) {
    val haptics = LocalHapticFeedback.current
    var scrubTimeMs by remember(result) { mutableLongStateOf(0L) }
    var activeSubTab by remember(result) { mutableStateOf(StudioResultSubTab.OVERVIEW) }
    var isVideoPlaying by remember(result) { mutableStateOf(false) }
    var showFixConsentDialog by remember(result) { mutableStateOf(false) }
    var localTrimToActiveSet by remember(result, trimExportToActiveSet) {
        mutableStateOf(trimExportToActiveSet)
    }
    LaunchedEffect(localTrimToActiveSet) {
        VideoWatermarkExporter.setStudioTrimToActiveSetPreference(localTrimToActiveSet)
    }
    DisposableEffect(Unit) {
        onDispose {
            VideoWatermarkExporter.setStudioTrimToActiveSetPreference(false)
        }
    }

    val activeBitmap = when {
        isAnalyzing -> null
        result != null -> result.finalPreviewBitmap
        else -> null
    }
    val imageBitmap = remember(activeBitmap) {
        activeBitmap?.takeIf { !it.isRecycled }?.asImageBitmap()
    }
    val isPortraitVideo = imageBitmap != null && imageBitmap.height > imageBitmap.width

    val liveJumpCount = when {
        isAnalyzing -> progress?.currentJumps ?: 0
        result != null -> result.jumpCount
        else -> 0
    }
    val badgeScale by animateFloatAsState(
        targetValue = if (isAnalyzing && liveJumpCount > 0) 1.04f else 1f,
        animationSpec = spring(dampingRatio = Spring.DampingRatioMediumBouncy),
        label = "videoBadgeBounce"
    )

    val hasCompletedPlayer = !isAnalyzing && result != null && result.sourceUri != null

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(DeepMidnight)
            .statusBarsPadding()
            .padding(start = 16.dp, end = 16.dp, top = 6.dp, bottom = 4.dp)
    ) {
        // 1. Compact Pinned Top Bar: Title (single-line locked) + Pick / Cancel Action
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "Video Studio",
                color = TextPrimary,
                fontSize = 21.sp,
                fontWeight = FontWeight.Bold,
                letterSpacing = (-0.4).sp,
                maxLines = 1,
                softWrap = false,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.weight(1f)
            )
            Spacer(Modifier.width(8.dp))
            if (isAnalyzing) {
                OutlinedButton(
                    onClick = {
                        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                        onCancelAnalysis()
                    },
                    shape = CircleShape,
                    border = BorderStroke(1.dp, DangerSoft),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = DangerSoft),
                    modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                ) {
                    Icon(Icons.Rounded.Close, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(4.dp))
                    Text(
                        text = "Cancel",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false
                    )
                }
            } else {
                OutlinedButton(
                    onClick = onPickVideo,
                    shape = CircleShape,
                    border = BorderStroke(1.dp, IceMint),
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = IceMint),
                    modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                ) {
                    Text(
                        text = "Pick Video(s)",
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false
                    )
                }
            }
        }

        Spacer(Modifier.height(6.dp))

        // 2. Unified Smooth Scroll Region: Mode/Precision Controls + Video Player + Sub-Tabs + Full-Space Graphs & Telemetry
        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (result == null || isAnalyzing) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Surface(
                        onClick = {
                            if (!isAnalyzing) {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onTogglePrecisionTier()
                            }
                        },
                        shape = CircleShape,
                        color = if (precisionTier == StudioPrecisionTier.HEAVY_VAR) IceMintSoft else MidnightSurface,
                        border = BorderStroke(
                            1.dp,
                            if (precisionTier == StudioPrecisionTier.HEAVY_VAR) IceMint else MidnightBorder
                        ),
                        modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                    ) {
                        Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)) {
                            Text(
                                text = precisionTier.badge,
                                color = if (precisionTier == StudioPrecisionTier.HEAVY_VAR) IceMint else TextPrimary,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.Bold,
                                maxLines = 1,
                                softWrap = false,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }

                    if (queueTotal > 1) {
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = if (isAnalyzing) {
                                "Queue $queueIndex/$queueTotal"
                            } else {
                                "${batchResults.size}/$queueTotal Done"
                            },
                            color = IceMint,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            softWrap = false,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }

                val isShuffleSelected = studioMode == VideoStudioMode.SHUFFLE_FOOTWORK || isShuffleMode
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    listOf(
                        VideoStudioMode.AUTO_HYBRID to "JumpRope",
                        VideoStudioMode.SHUFFLE_FOOTWORK to "Shuffle"
                    ).forEach { (modeItem, shortTitle) ->
                        val selected = if (modeItem == VideoStudioMode.SHUFFLE_FOOTWORK) isShuffleSelected else !isShuffleSelected
                        Surface(
                            onClick = {
                                if (!isAnalyzing) {
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    onSelectStudioMode(modeItem)
                                }
                            },
                            shape = RoundedCornerShape(14.dp),
                            color = if (selected) IceMint else MidnightSurface,
                            border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                            modifier = Modifier
                                .weight(1f)
                                .defaultMinSize(minHeight = 48.dp)
                        ) {
                            Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 8.dp)) {
                                Text(
                                    text = shortTitle,
                                    color = if (selected) DeepMidnight else TextSecondary,
                                    fontSize = 13.5.sp,
                                    fontWeight = FontWeight.Bold,
                                    textAlign = TextAlign.Center,
                                    maxLines = 1,
                                    softWrap = false,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                        }
                    }
                }
            } else {
                // Compact single-row metadata strip when a result is loaded (Freestyle Mode + Precision + Jumps/RPM)
                val isShuffleSelected = studioMode == VideoStudioMode.SHUFFLE_FOOTWORK || isShuffleMode
                val modeLabel = if (isShuffleSelected) "Shuffle" else "JumpRope"
                val shortTierLabel = if (precisionTier == StudioPrecisionTier.HEAVY_VAR) "Pro VAR" else "Quick"
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier.weight(1f)
                    ) {
                        Surface(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                val nextMode = if (isShuffleSelected) VideoStudioMode.AUTO_HYBRID else VideoStudioMode.SHUFFLE_FOOTWORK
                                onSelectStudioMode(nextMode)
                            },
                            shape = CircleShape,
                            color = MidnightSurface,
                            border = BorderStroke(1.dp, MidnightBorder),
                            modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                        ) {
                            Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)) {
                                Text(
                                    text = modeLabel,
                                    color = TextPrimary,
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 1,
                                    softWrap = false
                                )
                            }
                        }
                        Surface(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                onTogglePrecisionTier()
                            },
                            shape = CircleShape,
                            color = if (precisionTier == StudioPrecisionTier.HEAVY_VAR) IceMintSoft else MidnightSurface,
                            border = BorderStroke(
                                1.dp,
                                if (precisionTier == StudioPrecisionTier.HEAVY_VAR) IceMint else MidnightBorder
                            ),
                            modifier = Modifier.defaultMinSize(minWidth = 48.dp, minHeight = 48.dp)
                        ) {
                            Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)) {
                                Text(
                                    text = shortTierLabel,
                                    color = if (precisionTier == StudioPrecisionTier.HEAVY_VAR) IceMint else TextSecondary,
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 1,
                                    softWrap = false
                                )
                            }
                        }
                    }
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = "${result.jumpCount} jumps • ${result.averageRpm} RPM",
                        color = IceMint,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false
                    )
                }
            }

            if (hasCompletedPlayer && result != null && result.sourceUri != null) {
                SyncedSlowMoVideoPlayer(
                    sourceUri = result.sourceUri,
                    durationMs = result.durationMs,
                    poseFrames = result.poseFrames,
                    scrubTimeMs = scrubTimeMs,
                    onScrubTimeChanged = { scrubTimeMs = it },
                    isPortrait = isPortraitVideo,
                    result = result,
                    selectedSkeletonStyle = selectedSkeletonStyle,
                    onSelectSkeletonStyle = onSelectSkeletonStyle,
                    selectedSignatureGender = selectedSignatureGender,
                    onSelectSignatureGender = onSelectSignatureGender,
                    poseRenderMode = poseRenderMode,
                    onSelectPoseRenderMode = onSelectPoseRenderMode,
                    onPlaybackStateChanged = { isVideoPlaying = it },
                    forcePause = pausePlayback
                )

                // 4 Segmented Telemetry Sub-Tabs in Athlete Priority order
                AnimatedVisibility(
                    visible = StudioErgonomics.shouldShowSubTabs(isVideoPlaying),
                    enter = expandVertically() + fadeIn(),
                    exit = shrinkVertically() + fadeOut()
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        StudioErgonomics.ATHLETE_PRIORITY_SUB_TABS.forEach { tab ->
                            val selected = activeSubTab == tab
                            Surface(
                                onClick = {
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    activeSubTab = tab
                                },
                                shape = RoundedCornerShape(12.dp),
                                color = if (selected) IceMint else MidnightSurface,
                                border = BorderStroke(1.dp, if (selected) IceMint else MidnightBorder),
                                modifier = Modifier
                                    .weight(1f)
                                    .defaultMinSize(minHeight = 48.dp)
                            ) {
                                Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 4.dp)) {
                                    Text(
                                        text = tab.label,
                                        color = if (selected) DeepMidnight else TextSecondary,
                                        fontSize = 11.5.sp,
                                        fontWeight = FontWeight.Bold,
                                        textAlign = TextAlign.Center,
                                        maxLines = 1,
                                        softWrap = false,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                            }
                        }
                    }
                }
            }
            // Live decoding preview or Empty State when no completed result player is pinned
            if (isAnalyzing || result?.sourceUri == null) {
                val isFixedPreviewCard = isAnalyzing || imageBitmap != null
                Surface(
                    shape = RoundedCornerShape(22.dp),
                    color = MidnightSurface,
                    border = BorderStroke(1.dp, MidnightBorder),
                    modifier = if (isFixedPreviewCard) {
                        Modifier
                            .fillMaxWidth()
                            .height(if (isAnalyzing) 256.dp else if (isPortraitVideo) 270.dp else 220.dp)
                    } else {
                        Modifier
                            .fillMaxWidth()
                            .defaultMinSize(minHeight = 220.dp)
                    }
                ) {
                    Box(
                        modifier = if (isFixedPreviewCard) {
                            Modifier
                                .fillMaxSize()
                                .padding(10.dp)
                        } else {
                            Modifier
                                .fillMaxWidth()
                                .padding(10.dp)
                        }
                    ) {
                        if (isAnalyzing) {
                            StudioNeuralAnalysisVisualizer(
                                progress = progress,
                                liveJumpCount = liveJumpCount,
                                isShuffleMode = isShuffleMode,
                                precisionTier = precisionTier,
                                badgeScale = badgeScale,
                                modifier = Modifier.fillMaxSize()
                            )
                        } else if (imageBitmap != null) {
                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .clip(RoundedCornerShape(16.dp))
                                    .background(Color.Black)
                            ) {
                                Image(
                                    bitmap = imageBitmap,
                                    contentDescription = "Video Analysis Preview",
                                    contentScale = ContentScale.Fit,
                                    modifier = Modifier.fillMaxSize()
                                )

                                // Skeleton overlay intentionally disabled during active VAR analysis so CPU/GPU
                                // stay dedicated to MediaPipe Pose + ONNX inference (full skeleton renders in Studio Player).

                                Surface(
                                    shape = CircleShape,
                                    color = IceMint,
                                    modifier = Modifier
                                        .align(Alignment.TopEnd)
                                        .padding(10.dp)
                                        .scale(badgeScale)
                                ) {
                                    Text(
                                        text = "$liveJumpCount ${if (isShuffleMode) "Moves" else "Jumps"}",
                                        color = DeepMidnight,
                                        fontSize = 13.sp,
                                        fontWeight = FontWeight.ExtraBold,
                                        style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum"),
                                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp)
                                    )
                                }

                                val barProgress = when {
                                    isAnalyzing -> (progress?.fraction ?: 0f).coerceIn(0f, 1f)
                                    result != null -> 1f
                                    else -> 0f
                                }
                                LinearProgressIndicator(
                                    progress = { barProgress },
                                    color = IceMint,
                                    trackColor = Color.White.copy(alpha = 0.22f),
                                    strokeCap = StrokeCap.Round,
                                    modifier = Modifier
                                        .align(Alignment.BottomCenter)
                                        .fillMaxWidth()
                                        .padding(horizontal = 12.dp, vertical = 10.dp)
                                        .height(6.dp)
                                )
                            }
                        } else {
                            Column(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 18.dp, vertical = 22.dp),
                                horizontalAlignment = Alignment.CenterHorizontally,
                                verticalArrangement = Arrangement.Center
                            ) {
                                Surface(shape = CircleShape, color = IceMintSoft, modifier = Modifier.size(58.dp)) {
                                    Box(contentAlignment = Alignment.Center) {
                                        Icon(Icons.Rounded.Movie, null, tint = IceMint, modifier = Modifier.size(28.dp))
                                    }
                                }
                                Spacer(Modifier.height(12.dp))
                                Text(
                                    text = "Dual-Tier Neural VAR Video Studio",
                                    color = TextPrimary,
                                    fontSize = 16.sp,
                                    fontWeight = FontWeight.Bold,
                                    textAlign = TextAlign.Center
                                )
                                Spacer(Modifier.height(6.dp))
                                Text(
                                    text = "Pick 1 or multiple videos for Hybrid Pose (MediaPipe Full / ML Kit Fast), Sub-Foot Rope Vision, Trick Coaching, and Slow-Mo Telemetry.",
                                    color = TextSecondary,
                                    fontSize = 13.sp,
                                    textAlign = TextAlign.Center,
                                    lineHeight = 18.sp
                                )
                            }
                        }
                    }
                }
            }

            if (!errorMessage.isNullOrBlank()) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = DangerSoft.copy(alpha = 0.14f),
                    border = BorderStroke(1.dp, DangerSoft.copy(alpha = 0.5f)),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(
                        text = errorMessage,
                        color = DangerSoft,
                        fontSize = 13.sp,
                        modifier = Modifier.padding(14.dp)
                    )
                }
            }

            if (isAnalyzing) {
                val pct = ((progress?.fraction ?: 0f) * 100).toInt().coerceIn(0, 100)
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    color = MidnightSurface,
                    border = BorderStroke(1.dp, MidnightBorder),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(modifier = Modifier.padding(16.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = StudioErgonomics.formatAnalysisStageLabel(progress?.stage),
                                color = TextPrimary,
                                fontSize = 14.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f)
                            )
                            Spacer(Modifier.width(8.dp))
                            Text(
                                text = "$pct%",
                                color = IceMint,
                                fontSize = 14.sp,
                                fontWeight = FontWeight.Bold,
                                style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
                            )
                        }
                        Spacer(Modifier.height(12.dp))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            StudioMetricCard(
                                value = "${progress?.currentJumps ?: 0}",
                                label = if (isShuffleMode) "Moves" else "Jumps",
                                icon = Icons.AutoMirrored.Rounded.DirectionsRun,
                                modifier = Modifier.weight(1f)
                            )
                            StudioMetricCard(
                                value = "${progress?.currentRpm ?: 0}",
                                label = "Live RPM",
                                icon = Icons.Rounded.Speed,
                                modifier = Modifier.weight(1f)
                            )
                        }
                        Spacer(Modifier.height(10.dp))
                        // Secondary 3-stat live telemetry strip utilizing lower card space
                        Surface(
                            shape = RoundedCornerShape(14.dp),
                            color = DeepMidnight.copy(alpha = 0.72f),
                            border = BorderStroke(1.dp, MidnightBorder),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 8.dp, vertical = 10.dp),
                                horizontalArrangement = Arrangement.SpaceEvenly,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                CompactStudioStat(
                                    value = "${progress?.currentStreak ?: 0}",
                                    label = "Streak",
                                    accent = IceMint,
                                    modifier = Modifier.weight(1f)
                                )
                                CompactStudioStat(
                                    value = String.format(Locale.US, "%.1f", progress?.estimatedCalories ?: 0f),
                                    label = "Est. kcal",
                                    accent = TextPrimary,
                                    modifier = Modifier.weight(1f)
                                )
                                CompactStudioStat(
                                    value = if ((progress?.beatSyncScore ?: 0) > 0) "${progress?.beatSyncScore}%" else "--",
                                    label = "Beat Sync",
                                    accent = Color(0xFF38BDF8),
                                    modifier = Modifier.weight(1f)
                                )
                            }
                        }
                    }
                }

                // Live 3-stage Neural VAR Pipeline checklist to utilize lower viewport meaningfully
                StudioNeuralPipelineCard(
                    progress = progress,
                    precisionTier = precisionTier
                )
            } else if (result != null) {
                when (activeSubTab) {
                    StudioResultSubTab.OVERVIEW -> {
                        // Compact 4-Metric Summary Strip
                        Surface(
                            shape = RoundedCornerShape(16.dp),
                            color = MidnightSurface,
                            border = BorderStroke(1.dp, MidnightBorder),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 10.dp, vertical = 12.dp),
                                horizontalArrangement = Arrangement.SpaceEvenly,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                CompactStudioStat(
                                    value = "${result.jumpCount}",
                                    label = if (isShuffleMode) "Moves" else "Jumps",
                                    accent = IceMint,
                                    modifier = Modifier.weight(1f)
                                )
                                CompactStudioStat(
                                    value = "${result.averageRpm}",
                                    label = "RPM",
                                    accent = TextPrimary,
                                    modifier = Modifier.weight(1f)
                                )
                                CompactStudioStat(
                                    value = "${result.bestStreak}",
                                    label = "Streak",
                                    accent = TextPrimary,
                                    modifier = Modifier.weight(1f)
                                )
                                CompactStudioStat(
                                    value = String.format(Locale.US, "%.0f", result.estimatedCalories),
                                    label = "kcal",
                                    accent = TextPrimary,
                                    modifier = Modifier.weight(1f)
                                )
                            }
                        }

                        val plyo = result.plyometrics
                        val hasPlyometrics = plyo.avgJumpHeightCm > 0.5f ||
                            plyo.avgGctMs > 0 ||
                            plyo.reactiveStrengthIndex > 0.05f ||
                            plyo.lrSymmetryPct in 1..99
                        if (hasPlyometrics) {
                            Surface(
                                shape = RoundedCornerShape(16.dp),
                                color = MidnightSurface,
                                border = BorderStroke(1.dp, IceMint.copy(alpha = 0.35f)),
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Column(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .padding(horizontal = 12.dp, vertical = 12.dp),
                                    verticalArrangement = Arrangement.spacedBy(8.dp)
                                ) {
                                    Text(
                                        text = "Plyometrics Force-Plate",
                                        color = TextPrimary,
                                        fontSize = 13.sp,
                                        fontWeight = FontWeight.Bold
                                    )
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceEvenly,
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        CompactStudioStat(
                                            value = if (plyo.avgJumpHeightCm > 0.5f) {
                                                String.format(Locale.US, "%.1f cm", plyo.avgJumpHeightCm)
                                            } else {
                                                "--"
                                            },
                                            label = "Height",
                                            accent = IceMint,
                                            modifier = Modifier.weight(1f)
                                        )
                                        CompactStudioStat(
                                            value = if (plyo.avgGctMs > 0) "${plyo.avgGctMs} ms" else "--",
                                            label = "GCT",
                                            accent = TextPrimary,
                                            modifier = Modifier.weight(1f)
                                        )
                                        CompactStudioStat(
                                            value = if (plyo.reactiveStrengthIndex > 0.05f) {
                                                String.format(Locale.US, "%.2f", plyo.reactiveStrengthIndex)
                                            } else {
                                                "--"
                                            },
                                            label = "RSI",
                                            accent = Color(0xFF38BDF8),
                                            modifier = Modifier.weight(1f)
                                        )
                                        CompactStudioStat(
                                            value = if (plyo.lrSymmetryPct > 0) "${plyo.lrSymmetryPct}%" else "--",
                                            label = "L/R Sym",
                                            accent = if (plyo.lrSymmetryPct in 1..89) Color(0xFFF59E0B) else IceMint,
                                            modifier = Modifier.weight(1f)
                                        )
                                    }
                                }
                            }
                        }

                        if (batchResults.size > 1) {
                            Surface(
                                shape = RoundedCornerShape(16.dp),
                                color = MidnightSurface,
                                border = BorderStroke(1.dp, MidnightBorder),
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Column(
                                    modifier = Modifier.padding(12.dp),
                                    verticalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    Text(
                                        text = "Batch Summary (${batchResults.size} Videos)",
                                        color = TextPrimary,
                                        fontSize = 13.sp,
                                        fontWeight = FontWeight.Bold
                                    )
                                    batchResults.forEachIndexed { index, item ->
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.SpaceBetween,
                                            verticalAlignment = Alignment.CenterVertically
                                        ) {
                                            Text(
                                                text = "${index + 1}. ${item.fileName}",
                                                color = TextSecondary,
                                                fontSize = 11.5.sp,
                                                maxLines = 1,
                                                overflow = TextOverflow.Ellipsis,
                                                modifier = Modifier.weight(1f)
                                            )
                                            Spacer(Modifier.width(8.dp))
                                            Text(
                                                text = "${item.jumpCount} • ${item.averageRpm} RPM",
                                                color = IceMint,
                                                fontSize = 11.5.sp,
                                                fontWeight = FontWeight.SemiBold,
                                                style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
                                            )
                                        }
                                    }
                                }
                            }
                        }

                        val activeTrimWindow = remember(result) {
                            VideoWatermarkExporter.computeActiveSetTrimWindowMs(
                                telemetryEvents = result.telemetryEvents,
                                totalDurationMs = result.durationMs
                            )
                        }
                        val canTrimActiveSet = activeTrimWindow != null
                        val trimChecked = localTrimToActiveSet && canTrimActiveSet
                        Surface(
                            shape = RoundedCornerShape(16.dp),
                            color = MidnightSurface,
                            border = BorderStroke(
                                1.dp,
                                if (trimChecked) IceMint.copy(alpha = 0.65f) else MidnightBorder
                            ),
                            modifier = Modifier
                                .fillMaxWidth()
                                .defaultMinSize(minHeight = 52.dp)
                                .clip(RoundedCornerShape(16.dp))
                                .toggleable(
                                    value = trimChecked,
                                    enabled = canTrimActiveSet,
                                    role = Role.Switch,
                                    onValueChange = { checked ->
                                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        localTrimToActiveSet = checked
                                        onToggleTrimExportToActiveSet(checked)
                                    }
                                )
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    modifier = Modifier.weight(1f)
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.ContentCut,
                                        contentDescription = null,
                                        tint = if (trimChecked) IceMint else TextSecondary,
                                        modifier = Modifier.size(18.dp)
                                    )
                                    Spacer(Modifier.width(10.dp))
                                    Column {
                                        Text(
                                            text = "Trim to Active Set",
                                            color = if (canTrimActiveSet) TextPrimary else TextSecondary,
                                            fontSize = 13.sp,
                                            fontWeight = FontWeight.Bold,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                        Text(
                                            text = if (activeTrimWindow != null) {
                                                "Skip walk-in/out (±1.5s): ${formatStudioClock(activeTrimWindow.first)} - ${formatStudioClock(activeTrimWindow.second)}"
                                            } else {
                                                "Active jumps cover full clip"
                                            },
                                            color = if (trimChecked) IceMint else TextSecondary,
                                            style = androidx.compose.ui.text.TextStyle(
                                                fontFeatureSettings = "tnum",
                                                fontSize = 12.sp
                                            ),
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                    }
                                }
                                Spacer(Modifier.width(8.dp))
                                Switch(
                                    checked = trimChecked,
                                    enabled = canTrimActiveSet,
                                    onCheckedChange = null,
                                    colors = SwitchDefaults.colors(
                                        checkedThumbColor = DeepMidnight,
                                        checkedTrackColor = IceMint,
                                        uncheckedThumbColor = TextSecondary,
                                        uncheckedTrackColor = MidnightElevated
                                    )
                                )
                            }
                        }

                        Button(
                            onClick = { onShareResult(result) },
                            shape = CircleShape,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = IceMint,
                                contentColor = DeepMidnight
                            ),
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(48.dp)
                        ) {
                            Icon(Icons.Rounded.AutoAwesome, contentDescription = null, modifier = Modifier.size(17.dp))
                            Spacer(Modifier.width(7.dp))
                            Text("Export Video & Skeleton Studio", fontSize = 14.sp, fontWeight = FontWeight.Bold)
                        }

                        OutlinedButton(
                            onClick = { onSaveResultToHistory(result) },
                            shape = CircleShape,
                            border = BorderStroke(1.dp, IceMint.copy(alpha = 0.5f)),
                            colors = ButtonDefaults.outlinedButtonColors(
                                containerColor = MidnightSurface,
                                contentColor = TextPrimary
                            ),
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 48.dp)
                        ) {
                            Text("Auto-Saved • View in History", fontSize = 13.5.sp, fontWeight = FontWeight.SemiBold)
                            Spacer(Modifier.width(6.dp))
                            Icon(Icons.AutoMirrored.Rounded.ArrowForward, contentDescription = null, tint = IceMint, modifier = Modifier.size(17.dp))
                        }
                    }

                    StudioResultSubTab.SPEED -> {
                        SpeedAndSplitsTabPanel(
                            result = result,
                            scrubTimeMs = scrubTimeMs,
                            onScrubTimeChanged = { scrubTimeMs = it }
                        )
                    }

                    StudioResultSubTab.TRICKS -> {
                        val hasTricksOrForm = result.formScore > 0 || result.moveCounts.isNotEmpty() || result.detectedBpm > 0
                        if (hasTricksOrForm) {
                            Surface(
                                shape = RoundedCornerShape(16.dp),
                                color = MidnightSurface,
                                border = BorderStroke(1.dp, MidnightBorder),
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Column(
                                    modifier = Modifier.padding(12.dp),
                                    verticalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        Text(
                                            text = "AI Form, Trick & Rhythm",
                                            color = TextPrimary,
                                            fontSize = 13.sp,
                                            fontWeight = FontWeight.Bold,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis,
                                            modifier = Modifier.weight(1f)
                                        )
                                        Row(horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                                            if (result.detectedBpm > 0) {
                                                Surface(shape = CircleShape, color = MidnightElevated) {
                                                    Row(
                                                        modifier = Modifier.padding(horizontal = 7.dp, vertical = 3.dp),
                                                        verticalAlignment = Alignment.CenterVertically
                                                    ) {
                                                        Icon(Icons.Rounded.MusicNote, null, tint = IceMint, modifier = Modifier.size(11.dp))
                                                        Spacer(Modifier.width(3.dp))
                                                        Text(
                                                            text = "${result.detectedBpm} BPM",
                                                            color = TextPrimary,
                                                            fontSize = 11.sp,
                                                            fontWeight = FontWeight.Bold,
                                                            maxLines = 1,
                                                            softWrap = false
                                                        )
                                                    }
                                                }
                                            }
                                            if (result.formScore > 0) {
                                                Surface(shape = CircleShape, color = IceMintSoft) {
                                                    Text(
                                                        text = "Form ${result.formScore}%",
                                                        color = IceMint,
                                                        fontSize = 11.sp,
                                                        fontWeight = FontWeight.Bold,
                                                        maxLines = 1,
                                                        softWrap = false,
                                                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                                                    )
                                                }
                                            }
                                        }
                                    }
                                    if (result.formTip.isNotBlank()) {
                                        Text(
                                            text = result.formTip,
                                            color = TextSecondary,
                                            fontSize = 11.5.sp,
                                            maxLines = 2,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                    }
                                    if (result.moveCounts.isNotEmpty()) {
                                        if (result.telemetryEvents.isNotEmpty()) {
                                            Text(
                                                text = "Tap any trick chip to jump to its timestamp",
                                                color = TextSecondary,
                                                fontSize = 10.5.sp
                                            )
                                        }
                                        @OptIn(ExperimentalLayoutApi::class)
                                        FlowRow(
                                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                                            verticalArrangement = Arrangement.spacedBy(6.dp)
                                        ) {
                                            result.moveCounts.entries.sortedByDescending { it.value }.forEach { (move, count) ->
                                                val matchingEvents = remember(result, move) {
                                                    result.telemetryEvents.filter { it.move == move }
                                                }
                                                val isActiveMove = matchingEvents.any { abs(it.timestampMs - scrubTimeMs) <= 200L }
                                                Surface(
                                                    onClick = {
                                                        if (matchingEvents.isNotEmpty()) {
                                                            val nextEvent = matchingEvents.firstOrNull { it.timestampMs > scrubTimeMs + 100L }
                                                                ?: matchingEvents.first()
                                                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                            scrubTimeMs = nextEvent.timestampMs.coerceIn(0L, result.durationMs.coerceAtLeast(0L))
                                                        }
                                                    },
                                                    shape = CircleShape,
                                                    color = if (isActiveMove) IceMintSoft else MidnightElevated,
                                                    border = BorderStroke(1.dp, if (isActiveMove) IceMint else MidnightBorder),
                                                    modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                                                ) {
                                                    Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)) {
                                                        Text(
                                                            text = "${move.label} x$count",
                                                            color = if (isActiveMove) IceMint else TextPrimary,
                                                            style = androidx.compose.ui.text.TextStyle(
                                                                fontFeatureSettings = "tnum",
                                                                fontSize = 11.5.sp,
                                                                fontWeight = FontWeight.SemiBold
                                                            ),
                                                            maxLines = 1,
                                                            softWrap = false
                                                        )
                                                    }
                                                }
                                            }
                                            if (result.comboCount > 0) {
                                                val comboEvents = remember(result) {
                                                    result.telemetryEvents.filter { it.move != KineticMove.REGULAR }
                                                }
                                                Surface(
                                                    onClick = {
                                                        if (comboEvents.isNotEmpty()) {
                                                            val nextEvent = comboEvents.firstOrNull { it.timestampMs > scrubTimeMs + 100L }
                                                                ?: comboEvents.first()
                                                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                            scrubTimeMs = nextEvent.timestampMs.coerceIn(0L, result.durationMs.coerceAtLeast(0L))
                                                        }
                                                    },
                                                    shape = CircleShape,
                                                    color = IceMintSoft,
                                                    border = BorderStroke(1.dp, IceMint.copy(alpha = 0.5f)),
                                                    modifier = Modifier.defaultMinSize(minHeight = 48.dp)
                                                ) {
                                                    Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)) {
                                                        Text(
                                                            text = "${result.comboCount} Combos",
                                                            color = IceMint,
                                                            style = androidx.compose.ui.text.TextStyle(
                                                                fontFeatureSettings = "tnum",
                                                                fontSize = 11.5.sp,
                                                                fontWeight = FontWeight.Bold
                                                            ),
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
                        } else {
                            Surface(
                                shape = RoundedCornerShape(16.dp),
                                color = MidnightSurface,
                                border = BorderStroke(1.dp, MidnightBorder),
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Column(
                                    modifier = Modifier.padding(14.dp),
                                    verticalArrangement = Arrangement.spacedBy(4.dp)
                                ) {
                                    Text(
                                        text = "Trick & Form Summary",
                                        color = TextPrimary,
                                        fontSize = 13.5.sp,
                                        fontWeight = FontWeight.Bold
                                    )
                                    Text(
                                        text = "Steady ${result.jumpCount}-jump session (${result.trips} trips). Switch to Freestyle or Shuffle mode to classify combos and footwork tricks.",
                                        color = TextSecondary,
                                        fontSize = 12.sp,
                                        lineHeight = 17.sp
                                    )
                                }
                            }
                        }

                        if (result.telemetryEvents.isNotEmpty()) {
                            VideoSlowMoInspectorCard(
                                events = result.telemetryEvents,
                                onJumpToTimestampMs = { scrubTimeMs = it }
                            )
                        }
                    }

                    StudioResultSubTab.VAR_LAB -> {
                        VarRopeAndWaveTabPanel(
                            result = result,
                            scrubTimeMs = scrubTimeMs,
                            onScrubTimeChanged = { scrubTimeMs = it }
                        )

                        // [SIG-08] Privacy-preserving Active Learning telemetry fix (.jvxfix)
                        if (result.featureFrames.isNotEmpty()) {
                            Surface(
                                onClick = {
                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    showFixConsentDialog = true
                                },
                                shape = RoundedCornerShape(16.dp),
                                color = MidnightSurface,
                                border = BorderStroke(1.dp, MidnightBorder),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .defaultMinSize(minHeight = 56.dp)
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.BugReport,
                                        contentDescription = null,
                                        tint = IceMint,
                                        modifier = Modifier.size(20.dp)
                                    )
                                    Spacer(Modifier.width(10.dp))
                                    Column(modifier = Modifier.weight(1f)) {
                                        Text(
                                            text = "Report Count Error (.jvxfix)",
                                            color = TextPrimary,
                                            fontSize = 13.5.sp,
                                            fontWeight = FontWeight.Bold
                                        )
                                        Text(
                                            text = "Export anonymous +-1.5s 24-ch keypoints (~3 KB, no video/face)",
                                            color = TextSecondary,
                                            fontSize = 11.sp,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                    }
                                    Surface(shape = CircleShape, color = IceMintSoft) {
                                        Text(
                                            text = "FIX",
                                            color = IceMint,
                                            fontSize = 11.5.sp,
                                            fontWeight = FontWeight.ExtraBold,
                                            modifier = Modifier.padding(horizontal = 11.dp, vertical = 5.dp)
                                        )
                                    }
                                }
                            }
                        }

                        // [UI-01] Move raw .ZIP/.CSV telemetry logs behind a ⋮ Developer / Export Data menu
                        var devExportMenuExpanded by remember { mutableStateOf(false) }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = "Developer / Export Data",
                                color = TextSecondary,
                                fontSize = 12.sp,
                                fontWeight = FontWeight.SemiBold
                            )
                            Box {
                                IconButton(onClick = { devExportMenuExpanded = true }) {
                                    Icon(
                                        imageVector = Icons.Rounded.MoreVert,
                                        contentDescription = "Developer / Export Data",
                                        tint = TextPrimary
                                    )
                                }
                                DropdownMenu(
                                    expanded = devExportMenuExpanded,
                                    onDismissRequest = { devExportMenuExpanded = false }
                                ) {
                                    DropdownMenuItem(
                                        text = {
                                            Text(
                                                text = if (batchResults.size > 1) {
                                                    "Developer: Export All ${batchResults.size} Logs (.ZIP)"
                                                } else {
                                                    "Developer: Export Telemetry Log (.CSV)"
                                                }
                                            )
                                        },
                                        leadingIcon = {
                                            Icon(
                                                imageVector = if (batchResults.size > 1) Icons.Rounded.FolderZip else Icons.Rounded.Share,
                                                contentDescription = null,
                                                tint = IceMint
                                            )
                                        },
                                        onClick = {
                                            devExportMenuExpanded = false
                                            onShareDebugLogs()
                                        }
                                    )
                                }
                            }
                        }

                        if (showFixConsentDialog) {
                            val frozenCenterMs = remember { scrubTimeMs.coerceAtLeast(0L) }
                            AlertDialog(
                                onDismissRequest = { showFixConsentDialog = false },
                                containerColor = MidnightElevated,
                                titleContentColor = TextPrimary,
                                textContentColor = TextSecondary,
                                title = {
                                    Text(
                                        text = "Share Anonymous Count Fix (.jvxfix)?",
                                        fontWeight = FontWeight.Bold,
                                        fontSize = 16.sp,
                                        lineHeight = 22.sp
                                    )
                                },
                                text = {
                                    Text(
                                        text = "This exports ONLY a +-1.5 s window around $frozenCenterMs ms as ${FeatureFrame.NUM_CHANNELS}-channel normalized numeric keypoints (~3 KB, GZIP). Zero video frames, zero facial/image data, and zero personal identifiers are included. Select the error type to share via Android Share Sheet (e.g., GitHub Issue):",
                                        fontSize = 13.sp,
                                        lineHeight = 18.sp
                                    )
                                },
                                confirmButton = {
                                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                        TextButton(
                                            onClick = {
                                                showFixConsentDialog = false
                                                onExportActiveLearningFix(frozenCenterMs, CorrectionLabel.MISSED_JUMP, true)
                                            }
                                        ) {
                                            Text("Missed Jump", color = IceMint, fontWeight = FontWeight.Bold)
                                        }
                                        TextButton(
                                            onClick = {
                                                showFixConsentDialog = false
                                                onExportActiveLearningFix(frozenCenterMs, CorrectionLabel.FALSE_POSITIVE, true)
                                            }
                                        ) {
                                            Text("False Positive", color = DangerSoft, fontWeight = FontWeight.Bold)
                                        }
                                    }
                                },
                                dismissButton = {
                                    TextButton(onClick = { showFixConsentDialog = false }) {
                                        Text("Cancel", color = TextSecondary)
                                    }
                                }
                            )
                        }
                    }
                }
            } else {
                Button(
                    onClick = onPickVideo,
                    shape = CircleShape,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = IceMint,
                        contentColor = DeepMidnight
                    ),
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(54.dp)
                ) {
                    Icon(Icons.Rounded.UploadFile, contentDescription = null, modifier = Modifier.size(20.dp))
                    Spacer(Modifier.width(8.dp))
                    Text("Pick Video(s) from Gallery", fontSize = 15.sp, fontWeight = FontWeight.Bold)
                }
            }

            Spacer(Modifier.height(10.dp))
        }
    }
}

@Composable
private fun StudioMetricCard(
    value: String,
    label: String,
    icon: ImageVector,
    modifier: Modifier = Modifier
) {
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = MidnightSurface,
        border = BorderStroke(1.dp, MidnightBorder),
        modifier = modifier
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = value,
                    color = TextPrimary,
                    fontSize = 25.sp,
                    fontWeight = FontWeight.Bold,
                    style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum"),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Icon(icon, contentDescription = null, tint = IceMint, modifier = Modifier.size(20.dp))
            }
            Spacer(Modifier.height(4.dp))
            Text(text = label, color = TextSecondary, fontSize = 12.sp, maxLines = 1)
        }
    }
}

@Composable
private fun CompactStudioStat(
    value: String,
    label: String,
    accent: Color,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier.padding(horizontal = 4.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(
            text = value,
            color = accent,
            fontSize = 19.sp,
            fontWeight = FontWeight.ExtraBold,
            style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum"),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
        Text(
            text = label,
            color = TextSecondary,
            fontSize = 12.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1
        )
    }
}


/**
 * Lightweight zero-video Neural VAR loading visualizer shown during Studio analysis so the UI
 * stays engaging while keeping CPU/RAM 100% focused on MediaPipe Pose + ONNX inference.
 */
@Composable
private fun StudioNeuralAnalysisVisualizer(
    progress: VideoAnalysisProgress?,
    liveJumpCount: Int,
    isShuffleMode: Boolean,
    precisionTier: StudioPrecisionTier,
    badgeScale: Float,
    modifier: Modifier = Modifier
) {
    val fraction = (progress?.fraction ?: 0f).coerceIn(0f, 1f)
    val pct = (fraction * 100f).toInt().coerceIn(0, 100)
    val currentRpm = progress?.currentRpm ?: 0
    val currentTimeMs = progress?.currentTimeMs ?: 0L
    val durationMs = progress?.durationMs ?: 0L

    val infiniteTransition = rememberInfiniteTransition(label = "studioNeuralScanner")
    val orbitAngle by infiniteTransition.animateFloat(
        initialValue = 0f,
        targetValue = 360f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 3600, easing = LinearEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "neuralOrbitAngle"
    )
    val wavePhase by infiniteTransition.animateFloat(
        initialValue = 0f,
        targetValue = (2.0 * PI).toFloat(),
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 1500, easing = LinearEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "neuralWavePhase"
    )
    val pulseRadiusFrac by infiniteTransition.animateFloat(
        initialValue = 0.72f,
        targetValue = 1.18f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 1900, easing = LinearEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "neuralPulse"
    )

    val skyMint = Color(0xFF38BDF8)
    val deepPanel = Color(0xFF0A101D)
    val density = LocalDensity.current
    val progressBrush = remember { Brush.sweepGradient(listOf(IceMint, skyMint, IceMint)) }
    val pulseStroke = remember(density) { with(density) { Stroke(width = 1.5.dp.toPx()) } }
    val trackStroke = remember(density) { with(density) { Stroke(width = 5.dp.toPx()) } }
    val progressArcStroke = remember(density) { with(density) { Stroke(width = 5.dp.toPx(), cap = StrokeCap.Round) } }
    val orbitArcStroke = remember(density) { with(density) { Stroke(width = 2.dp.toPx(), cap = StrokeCap.Round) } }

    Box(
        modifier = modifier
            .clip(RoundedCornerShape(16.dp))
            .background(
                Brush.radialGradient(
                    colors = listOf(Color(0xFF132238), deepPanel)
                )
            )
    ) {
        // Pure-Canvas animated radar ring + 24-ch live telemetry waveform (zero bitmap allocations)
        Canvas(modifier = Modifier.fillMaxSize()) {
            val cx = size.width * 0.5f
            val cy = size.height * 0.45f
            val baseRadius = minOf(size.width, size.height) * 0.25f

            // Subtle tactical grid lines
            val gridColor = Color.White.copy(alpha = 0.04f)
            val step = 28.dp.toPx()
            var gx = step
            while (gx < size.width) {
                drawLine(gridColor, Offset(gx, 0f), Offset(gx, size.height), strokeWidth = 1f)
                gx += step
            }
            var gy = step
            while (gy < size.height) {
                drawLine(gridColor, Offset(0f, gy), Offset(size.width, gy), strokeWidth = 1f)
                gy += step
            }

            // Expanding sonar pulse ring
            val pulseAlpha = ((1.18f - pulseRadiusFrac) / 0.46f).coerceIn(0f, 1f) * 0.28f
            drawCircle(
                color = IceMint.copy(alpha = pulseAlpha),
                radius = baseRadius * pulseRadiusFrac,
                center = Offset(cx, cy),
                style = pulseStroke
            )

            // Outer subtle track ring
            drawCircle(
                color = Color.White.copy(alpha = 0.08f),
                radius = baseRadius,
                center = Offset(cx, cy),
                style = trackStroke
            )

            // Active progress arc (Ice Mint -> Sky Mint)
            val arcTopLeft = Offset(cx - baseRadius, cy - baseRadius)
            val arcSize = Size(baseRadius * 2f, baseRadius * 2f)
            drawArc(
                brush = progressBrush,
                startAngle = -90f,
                sweepAngle = (fraction * 360f).coerceAtLeast(18f),
                useCenter = false,
                topLeft = arcTopLeft,
                size = arcSize,
                style = progressArcStroke
            )

            // Rotating outer scanner accent arc
            val outerR = baseRadius + 9.dp.toPx()
            drawArc(
                color = skyMint.copy(alpha = 0.55f),
                startAngle = orbitAngle,
                sweepAngle = 54f,
                useCenter = false,
                topLeft = Offset(cx - outerR, cy - outerR),
                size = Size(outerR * 2f, outerR * 2f),
                style = orbitArcStroke
            )

            // 16-bar animated kinematic signal equalizer along lower band
            val barCount = 16
            val barAreaWidth = size.width * 0.72f
            val barStartX = (size.width - barAreaWidth) * 0.5f
            val barSlot = barAreaWidth / barCount
            val barWidth = (barSlot * 0.48f).coerceAtLeast(3.dp.toPx())
            val maxBarH = 22.dp.toPx()
            val minBarH = 4.dp.toPx()
            val barBottomY = size.height - 28.dp.toPx()
            val energyBoost = if (currentRpm > 0) (currentRpm / 180f).coerceIn(0.45f, 1.0f) else 0.55f

            for (i in 0 until barCount) {
                val centerWeight = 1f - kotlin.math.abs((i - (barCount - 1) * 0.5f) / (barCount * 0.5f)) * 0.45f
                val wave = 0.5f + 0.5f * sin(wavePhase + i * 0.62f)
                val barH = minBarH + (maxBarH - minBarH) * wave * energyBoost * centerWeight
                val bx = barStartX + i * barSlot + (barSlot - barWidth) * 0.5f
                val barColor = if (i % 3 == 0) skyMint.copy(alpha = 0.72f) else IceMint.copy(alpha = 0.78f)
                drawRoundRect(
                    color = barColor,
                    topLeft = Offset(bx, barBottomY - barH),
                    size = Size(barWidth, barH),
                    cornerRadius = CornerRadius(barWidth * 0.5f, barWidth * 0.5f)
                )
            }
        }

        // Top-Left: Detected Move / Scanning Status Pill
        val topLeftLabel = if (progress != null && liveJumpCount > 0) {
            buildString {
                append(progress.currentMove.label.uppercase(Locale.US))
                if (progress.detectedBpm > 0) append(" • ${progress.detectedBpm} BPM")
            }
        } else {
            if (precisionTier == StudioPrecisionTier.HEAVY_VAR) "NEURAL VAR SCAN" else "FAST 30FPS SCAN"
        }
        Surface(
            shape = CircleShape,
            color = DeepMidnight.copy(alpha = 0.86f),
            border = BorderStroke(1.dp, IceMint.copy(alpha = 0.40f)),
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(10.dp)
        ) {
            Text(
                text = topLeftLabel,
                color = IceMint,
                fontSize = 11.sp,
                fontWeight = FontWeight.Bold,
                modifier = Modifier.padding(horizontal = 11.dp, vertical = 5.dp)
            )
        }

        // Top-Right: Pulsing Live Jump Counter Badge
        Surface(
            shape = CircleShape,
            color = IceMint,
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(10.dp)
                .scale(badgeScale)
        ) {
            Text(
                text = "$liveJumpCount ${if (isShuffleMode) "Moves" else "Jumps"}",
                color = DeepMidnight,
                fontSize = 12.5.sp,
                fontWeight = FontWeight.ExtraBold,
                style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum"),
                modifier = Modifier.padding(horizontal = 13.dp, vertical = 5.dp)
            )
        }

        // Center: Percentage + Compact Engine Caption inside the Orbital Ring
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            modifier = Modifier
                .align(Alignment.Center)
                .padding(bottom = 22.dp)
        ) {
            Text(
                text = "$pct%",
                color = TextPrimary,
                fontSize = 26.sp,
                fontWeight = FontWeight.ExtraBold,
                style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
            )
            Text(
                text = if (durationMs > 0L) {
                    "${formatStudioClock(currentTimeMs)} / ${formatStudioClock(durationMs)}"
                } else {
                    "24-CH POSE + ROPE"
                },
                color = TextSecondary,
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium,
                style = androidx.compose.ui.text.TextStyle(fontFeatureSettings = "tnum")
            )
        }

        // Bottom: Slim Progress Bar
        LinearProgressIndicator(
            progress = { fraction },
            color = IceMint,
            trackColor = Color.White.copy(alpha = 0.14f),
            strokeCap = StrokeCap.Round,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 10.dp)
                .height(6.dp)
        )
    }
}

private fun formatStudioClock(ms: Long): String {
    val totalSec = (ms.coerceAtLeast(0L) / 1000L).toInt()
    val min = totalSec / 60
    val sec = totalSec % 60
    return String.format(Locale.US, "%d:%02d", min, sec)
}


@Composable
private fun StudioNeuralPipelineCard(
    progress: VideoAnalysisProgress?,
    precisionTier: StudioPrecisionTier
) {
    val fraction = (progress?.fraction ?: 0f).coerceIn(0f, 1f)
    val bpm = progress?.detectedBpm ?: 0
    val currentTimeMs = progress?.currentTimeMs ?: 0L
    val durationMs = progress?.durationMs ?: 0L

    val audioDone = fraction >= 0.12f
    val poseDone = fraction >= 0.94f
    val poseActive = audioDone && !poseDone
    val varActive = poseDone

    Surface(
        shape = RoundedCornerShape(20.dp),
        color = MidnightSurface,
        border = BorderStroke(1.dp, MidnightBorder),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Neural VAR Pipeline",
                    color = TextPrimary,
                    fontSize = 13.5.sp,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = if (precisionTier == StudioPrecisionTier.HEAVY_VAR) "CPU-OPTIMIZED • NO PREVIEW" else "FAST 30FPS • NO PREVIEW",
                    color = Color(0xFF38BDF8),
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Bold
                )
            }

            PipelineStageRow(
                title = "1. Audio & Beat-Sync DSP",
                detail = if (bpm > 0) "$bpm BPM rhythm locked" else "Scanning shoe impact & rope whoosh",
                status = if (audioDone) "DONE" else "ACTIVE",
                isDone = audioDone,
                isActive = !audioDone
            )
            PipelineStageRow(
                title = "2. 30 FPS Pose & Rope Vision",
                detail = if (durationMs > 0L) {
                    "Scanned ${formatStudioClock(currentTimeMs)} of ${formatStudioClock(durationMs)}"
                } else {
                    "Extracting 24-ch kinematic signals"
                },
                status = when {
                    poseDone -> "DONE"
                    poseActive -> "ACTIVE"
                    else -> "NEXT"
                },
                isDone = poseDone,
                isActive = poseActive
            )
            PipelineStageRow(
                title = "3. Bidirectional VAR Peak Lock",
                detail = "Anti-FP shuffle suppression & sub-frame refinement",
                status = if (varActive) "ACTIVE" else "NEXT",
                isDone = false,
                isActive = varActive
            )
        }
    }
}

@Composable
private fun PipelineStageRow(
    title: String,
    detail: String,
    status: String,
    isDone: Boolean,
    isActive: Boolean
) {
    val badgeBg = when {
        isDone -> IceMintSoft
        isActive -> Color(0xFF38BDF8).copy(alpha = 0.16f)
        else -> DeepMidnight.copy(alpha = 0.7f)
    }
    val badgeFg = when {
        isDone -> IceMint
        isActive -> Color(0xFF38BDF8)
        else -> TextSecondary
    }
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                color = if (isDone || isActive) TextPrimary else TextSecondary,
                fontSize = 12.5.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = detail,
                color = TextSecondary,
                fontSize = 11.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
        Spacer(Modifier.width(8.dp))
        Surface(
            shape = CircleShape,
            color = badgeBg,
            border = BorderStroke(1.dp, badgeFg.copy(alpha = 0.4f))
        ) {
            Text(
                text = status,
                color = badgeFg,
                fontSize = 10.sp,
                fontWeight = FontWeight.Bold,
                modifier = Modifier.padding(horizontal = 9.dp, vertical = 3.dp)
            )
        }
    }
}

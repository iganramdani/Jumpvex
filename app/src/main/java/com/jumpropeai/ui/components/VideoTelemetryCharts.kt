package com.jumpropeai.ui.components

import android.net.Uri
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ui.shared.SignatureGender
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.shared.StudioPoseRenderMode
import com.jumpropeai.ui.studio.StudioSpeedAndSplitsGraphs
import com.jumpropeai.ui.studio.StudioVarAndLegDriveGraphs
import com.jumpropeai.ui.studio.StudioVideoPlayer
import com.jumpropeai.video.VideoAnalysisResult

/**
 * Facade delegating to [StudioVideoPlayer] (fit-inside pillarbox, 0.25x-1.0x speed dropdown,
 * 3 pose modes, zero-GC skeleton styles).
 */
@Composable
fun SyncedSlowMoVideoPlayer(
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
    StudioVideoPlayer(
        sourceUri = sourceUri,
        durationMs = durationMs,
        poseFrames = poseFrames,
        scrubTimeMs = scrubTimeMs,
        onScrubTimeChanged = onScrubTimeChanged,
        isPortrait = isPortrait,
        result = result,
        selectedSkeletonStyle = selectedSkeletonStyle,
        onSelectSkeletonStyle = onSelectSkeletonStyle,
        selectedSignatureGender = selectedSignatureGender,
        onSelectSignatureGender = onSelectSignatureGender,
        poseRenderMode = poseRenderMode,
        onSelectPoseRenderMode = onSelectPoseRenderMode,
        onPlaybackStateChanged = onPlaybackStateChanged,
        forcePause = forcePause,
        modifier = modifier
    )
}

@Composable
fun SpeedAndSplitsTabPanel(
    result: VideoAnalysisResult,
    scrubTimeMs: Long,
    onScrubTimeChanged: (Long) -> Unit,
    modifier: Modifier = Modifier
) {
    StudioSpeedAndSplitsGraphs(
        result = result,
        scrubTimeMs = scrubTimeMs,
        onScrubTimeChanged = onScrubTimeChanged,
        modifier = modifier
    )
}

@Composable
fun VarRopeAndWaveTabPanel(
    result: VideoAnalysisResult,
    scrubTimeMs: Long,
    onScrubTimeChanged: (Long) -> Unit,
    modifier: Modifier = Modifier
) {
    StudioVarAndLegDriveGraphs(
        result = result,
        scrubTimeMs = scrubTimeMs,
        onScrubTimeChanged = onScrubTimeChanged,
        modifier = modifier
    )
}

@Composable
fun VideoTelemetryDashboard(
    result: VideoAnalysisResult,
    scrubTimeMs: Long,
    onScrubTimeChanged: (Long) -> Unit,
    modifier: Modifier = Modifier
) {
    Column(modifier = modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        SpeedAndSplitsTabPanel(result, scrubTimeMs, onScrubTimeChanged)
        VarRopeAndWaveTabPanel(result, scrubTimeMs, onScrubTimeChanged)
    }
}

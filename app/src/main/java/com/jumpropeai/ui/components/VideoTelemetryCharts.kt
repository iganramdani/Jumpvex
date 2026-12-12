package com.jumpropeai.ui.components

import android.net.Uri
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.jumpropeai.ai.IjrcSprintSummary
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ui.shared.SignatureGender
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.shared.StudioPoseRenderMode
import com.jumpropeai.ui.studio.StudioSpeedAndSplitsGraphs
import com.jumpropeai.ui.studio.StudioVarAndLegDriveGraphs
import com.jumpropeai.ui.studio.StudioVideoPlayer
import com.jumpropeai.ui.theme.DeepMidnight
import com.jumpropeai.ui.theme.IceMint
import com.jumpropeai.ui.theme.MidnightBorder
import com.jumpropeai.ui.theme.MidnightSurface
import com.jumpropeai.ui.theme.TextSecondary
import com.jumpropeai.video.VideoAnalysisResult
import java.util.Locale

private val SkyCyan = Color(0xFF38BDF8)
private val GoldAccent = Color(0xFFF59E0B)

/**
 * Facade delegating to [StudioVideoPlayer] (fit-inside pillarbox, 0.25x-1.0x speed dropdown,
 * 3 pose modes, 5 zero-GC skeleton styles).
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
fun IjrcCompetitionScoreboardCard(ijrc: IjrcSprintSummary, modifier: Modifier = Modifier) {
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = MidnightSurface,
        border = BorderStroke(1.dp, IceMint.copy(alpha = 0.65f)),
        modifier = modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(14.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "IJRC Official Judge Scoreboard",
                    color = IceMint,
                    fontSize = 13.5.sp,
                    fontWeight = FontWeight.ExtraBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f)
                )
                if (ijrc.buzzerWindow.detected) {
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = String.format(
                            Locale.US,
                            "%.1f–%.1fs",
                            ijrc.buzzerWindow.startBuzzerMs / 1000.0,
                            ijrc.buzzerWindow.endBuzzerMs / 1000.0
                        ),
                        color = SkyCyan,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        softWrap = false
                    )
                }
            }

            Spacer(Modifier.height(10.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                IjrcStatBox(
                    title = "Right-Foot (Judge)",
                    value = "${ijrc.rightFootJudgeScore}",
                    sub = "Official Tally",
                    accent = IceMint,
                    modifier = Modifier.weight(1f)
                )
                IjrcStatBox(
                    title = "Total Steps (L+R)",
                    value = "${ijrc.totalAlternatingSteps}",
                    sub = "${ijrc.averageStepSpm} SPM",
                    accent = SkyCyan,
                    modifier = Modifier.weight(1f)
                )
                IjrcStatBox(
                    title = "Rope Turns",
                    value = "${ijrc.verifiedRopeTurns}",
                    sub = "Peak ${ijrc.peakRopeRpm}",
                    accent = GoldAccent,
                    modifier = Modifier.weight(1f)
                )
            }
        }
    }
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
        result.ijrcSummary?.takeIf { it.isCompetitionSprintDetected }?.let {
            IjrcCompetitionScoreboardCard(it)
        }
        SpeedAndSplitsTabPanel(result, scrubTimeMs, onScrubTimeChanged)
        VarRopeAndWaveTabPanel(result, scrubTimeMs, onScrubTimeChanged)
    }
}

@Composable
private fun IjrcStatBox(
    title: String,
    value: String,
    sub: String,
    accent: Color,
    modifier: Modifier = Modifier
) {
    Surface(
        shape = RoundedCornerShape(14.dp),
        color = DeepMidnight,
        border = BorderStroke(1.dp, MidnightBorder),
        modifier = modifier
    ) {
        Column(
            modifier = Modifier.padding(vertical = 8.dp, horizontal = 6.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text(text = title, color = TextSecondary, fontSize = 10.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Spacer(Modifier.height(2.dp))
            Text(text = value, color = accent, fontSize = 20.sp, fontWeight = FontWeight.ExtraBold)
            Text(text = sub, color = TextSecondary, fontSize = 10.5.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }
}

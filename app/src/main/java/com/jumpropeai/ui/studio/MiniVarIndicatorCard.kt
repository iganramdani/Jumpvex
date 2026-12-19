package com.jumpropeai.ui.studio

import androidx.compose.animation.AnimatedContent
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.jumpropeai.ai.temporal.MiniVarStatus
import com.jumpropeai.ai.temporal.MiniVarSummary
import com.jumpropeai.ui.theme.DeepMidnight
import com.jumpropeai.ui.theme.IceMint
import com.jumpropeai.ui.theme.IceMintSoft
import com.jumpropeai.ui.theme.MidnightBorder
import com.jumpropeai.ui.theme.MidnightElevated
import com.jumpropeai.ui.theme.MidnightSurface
import com.jumpropeai.ui.theme.TextPrimary
import com.jumpropeai.ui.theme.TextSecondary
import java.util.Locale
import kotlin.math.roundToInt

enum class MiniVarDisplayMode(val label: String) {
    SIMPLE("Simple"),
    EXPERT("Expert")
}

private val SkyMintAccent = Color(0xFF38BDF8)
private val VetoAmberAccent = Color(0xFFF59E0B)
private val VetoAmberSoft = Color(0x26F59E0B)
private val SkyMintSoft = Color(0x2438BDF8)

/**
 * Dual-mode (Newbie-Friendly `Simple` vs Technical `Expert`) Mini-VAR status strip
 * rendered inside Video Studio Overview without overlapping the video player canvas.
 */
@Composable
fun MiniVarIndicatorCard(
    summary: MiniVarSummary,
    modifier: Modifier = Modifier
) {
    var mode by rememberSaveable { mutableStateOf(MiniVarDisplayMode.SIMPLE) }

    val (badgeText, accentColor, badgeFill, newbieExplanation) = when (summary.status) {
        MiniVarStatus.VERIFIED -> MiniVarVisualSpec(
            badgeText = "VAR Verified",
            accentColor = IceMint,
            badgeFill = IceMintSoft,
            newbieExplanation = "Rope handle and jump motion verified."
        )
        MiniVarStatus.ROPELESS_VETO -> MiniVarVisualSpec(
            badgeText = "No Rope Detected",
            accentColor = VetoAmberAccent,
            badgeFill = VetoAmberSoft,
            newbieExplanation = "Count set to 0 because no jump rope handle was detected."
        )
        MiniVarStatus.POSE_ONLY -> MiniVarVisualSpec(
            badgeText = "Pose AI Active",
            accentColor = SkyMintAccent,
            badgeFill = SkyMintSoft,
            newbieExplanation = "Verified using 24-ch body motion AI."
        )
    }

    Surface(
        shape = RoundedCornerShape(16.dp),
        color = MidnightSurface,
        border = BorderStroke(1.dp, accentColor.copy(alpha = 0.35f)),
        modifier = modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    shape = RoundedCornerShape(10.dp),
                    color = badgeFill,
                    border = BorderStroke(1.dp, accentColor.copy(alpha = 0.6f))
                ) {
                    Text(
                        text = badgeText,
                        color = accentColor,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                    )
                }

                // 2-Mode Toggle: Simple (Newbie-Friendly) vs Expert (Technical Telemetry)
                Surface(
                    shape = RoundedCornerShape(12.dp),
                    color = MidnightElevated,
                    border = BorderStroke(1.dp, MidnightBorder)
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        MiniVarDisplayMode.entries.forEach { option ->
                            val selected = mode == option
                            Box(
                                contentAlignment = Alignment.Center,
                                modifier = Modifier
                                    .heightIn(min = 48.dp)
                                    .semantics {
                                        contentDescription = "Mini-VAR ${option.label} mode"
                                    }
                                    .clickable(role = Role.Tab) { mode = option }
                                    .padding(horizontal = 4.dp, vertical = 4.dp)
                            ) {
                                Surface(
                                    shape = RoundedCornerShape(8.dp),
                                    color = if (selected) accentColor else Color.Transparent
                                ) {
                                    Text(
                                        text = option.label,
                                        color = if (selected) DeepMidnight else TextSecondary,
                                        fontSize = 12.sp,
                                        fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                                    )
                                }
                            }
                        }
                    }
                }
            }

            AnimatedContent(
                targetState = mode,
                label = "MiniVarModeContent"
            ) { currentMode ->
                if (currentMode == MiniVarDisplayMode.SIMPLE) {
                    Text(
                        text = newbieExplanation,
                        color = TextSecondary,
                        fontSize = 12.sp,
                        lineHeight = 16.sp
                    )
                } else {
                    MiniVarExpertTelemetry(summary = summary, accentColor = accentColor)
                }
            }
        }
    }
}

private data class MiniVarVisualSpec(
    val badgeText: String,
    val accentColor: Color,
    val badgeFill: Color,
    val newbieExplanation: String
)

internal fun safeMiniVarPercent(prob: Float): Int =
    if (prob.isFinite()) (prob.coerceIn(0f, 1f) * 100f).roundToInt() else 0

@Composable
private fun MiniVarExpertTelemetry(
    summary: MiniVarSummary,
    accentColor: Color
) {
    val posePct = "${safeMiniVarPercent(summary.poseProb)}%"
    val handleValue = when {
        summary.hasEyes && summary.eyeScaleConfidence.isFinite() && summary.eyeScaleConfidence < 0.35f ->
            "${safeMiniVarPercent(summary.handleProb ?: 0f)}% (Wide)"
        summary.hasEyes ->
            "${safeMiniVarPercent(summary.handleProb ?: 0f)}%"
        else -> "Off"
    }
    val audioValue = when {
        summary.hasEars -> "${safeMiniVarPercent(summary.whipProb ?: 0f)}%"
        summary.whipProb != null -> "Muted/BGM"
        else -> "Off"
    }
    val tnumStyle = TextStyle(
        fontFeatureSettings = "tnum",
        fontSize = 13.sp,
        fontWeight = FontWeight.Bold
    )

    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            ExpertRefereeCell(
                label = "Pose 24-ch",
                value = posePct,
                valueColor = TextPrimary,
                valueStyle = tnumStyle,
                modifier = Modifier.weight(1f)
            )
            ExpertRefereeCell(
                label = "Handle Eyes",
                value = handleValue,
                valueColor = if (summary.hasEyes) accentColor else TextSecondary,
                valueStyle = tnumStyle,
                modifier = Modifier.weight(1f)
            )
            ExpertRefereeCell(
                label = "Audio Ears",
                value = audioValue,
                valueColor = if (summary.hasEars) IceMint else TextSecondary,
                valueStyle = tnumStyle,
                modifier = Modifier.weight(1f)
            )
        }

        val scalePct = safeMiniVarPercent(summary.eyeScaleConfidence)
        val fusedPct = safeMiniVarPercent(summary.fusedProb)
        val vetoLabel = if (summary.ropelessVeto) "TRIGGERED" else "CLEAR"
        val srcLabel = if (summary.usedCache) "Sidecar Cache" else "Live Pass"
        Text(
            text = String.format(
                Locale.US,
                "Fused %d%%  |  Refs %d/3  |  Eye Scale %d%%  |  Crops %d  |  Veto %s  |  %s",
                fusedPct,
                summary.activeReferees,
                scalePct,
                summary.cropsSampled,
                vetoLabel,
                srcLabel
            ),
            color = TextSecondary,
            style = TextStyle(
                fontFeatureSettings = "tnum",
                fontSize = 12.sp,
                lineHeight = 16.sp
            )
        )
    }
}

@Composable
private fun ExpertRefereeCell(
    label: String,
    value: String,
    valueColor: Color,
    valueStyle: TextStyle,
    modifier: Modifier = Modifier
) {
    Surface(
        shape = RoundedCornerShape(10.dp),
        color = MidnightElevated,
        border = BorderStroke(1.dp, MidnightBorder),
        modifier = modifier
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            Text(
                text = label,
                color = TextSecondary,
                fontSize = 12.sp
            )
            Text(
                text = value,
                color = valueColor,
                style = valueStyle
            )
        }
    }
}

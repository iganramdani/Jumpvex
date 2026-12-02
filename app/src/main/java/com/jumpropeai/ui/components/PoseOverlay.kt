package com.jumpropeai.ui.components

import android.graphics.RectF
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.shared.SkeletonStyleRenderer

/**
 * Draws the AI-detected body pose skeleton on top of the CameraX PreviewView or Video Studio preview.
 * Delegates to the shared zero-allocation native-Canvas [SkeletonStyleRenderer] for 1:1 parity
 * between live preview, Video Studio inspection, and MP4 export.
 */
@Composable
fun PoseOverlay(
    poseFrame: PoseFrame?,
    isAirborne: Boolean,
    modifier: Modifier = Modifier,
    minConfidence: Float = 0.5f,
    fitCenter: Boolean = false,
    skeletonStyle: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME
) {
    val renderer = remember { SkeletonStyleRenderer() }
    val destRect = remember { RectF() }

    Canvas(modifier = modifier.fillMaxSize()) {
        val frame = poseFrame ?: return@Canvas
        if (frame.imageWidth <= 0 || frame.imageHeight <= 0 || frame.landmarks.isEmpty()) {
            return@Canvas
        }
        destRect.set(0f, 0f, size.width, size.height)
        drawIntoCanvas { canvas ->
            renderer.draw(
                canvas = canvas.nativeCanvas,
                frame = frame,
                destRect = destRect,
                style = skeletonStyle,
                isAirborne = isAirborne,
                minConfidence = minConfidence,
                fitCenter = fitCenter
            )
        }
    }
}

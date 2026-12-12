package com.jumpropeai.ui.components

import android.graphics.RectF
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.platform.LocalContext
import com.jumpropeai.ai.PoseFrame
import com.jumpropeai.ui.shared.KenneyHeadAtlas
import com.jumpropeai.ui.shared.SkeletonCoordinateMapper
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
    fitCenter: Boolean = true,
    skeletonStyle: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME,
    isLiveFrontCamera: Boolean = true,
    isAsymmetryOrTripAlert: Boolean = false,
    hologramOpacity: Float = SkeletonCoordinateMapper.HOLOGRAM_AVATAR_OPACITY
) {
    val appContext = LocalContext.current.applicationContext
    val renderer = remember { SkeletonStyleRenderer() }
    val destRect = remember { RectF() }
    var atlasReady by remember { mutableStateOf(KenneyHeadAtlas.isPrewarmed) }

    LaunchedEffect(appContext) {
        if (!atlasReady) {
            KenneyHeadAtlas.prewarm(appContext)
            atlasReady = KenneyHeadAtlas.isPrewarmed
        }
    }

    Canvas(modifier = modifier.fillMaxSize()) {
        // Subscribe draw pass to async pre-warm completion so paused frames redraw immediately
        @Suppress("UNUSED_VARIABLE")
        val atlasReadySnapshot = atlasReady
        val frame = poseFrame
        if (frame == null || frame.imageWidth <= 0 || frame.imageHeight <= 0 || frame.landmarks.isEmpty()) {
            renderer.reset()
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
                fitCenter = fitCenter,
                isLiveFrontCamera = isLiveFrontCamera,
                isAsymmetryOrTripAlert = isAsymmetryOrTripAlert,
                hologramOpacity = hologramOpacity
            )
        }
    }
}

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
import com.jumpropeai.ui.shared.SignatureGender
import com.jumpropeai.ui.shared.SkeletonCoordinateMapper
import com.jumpropeai.ui.shared.SkeletonStyle
import com.jumpropeai.ui.shared.SkeletonStyleRenderer

/**
 * Draws the unified 26-keypoint Halpe26 body pose skeleton (including Head, Neck, HipCenter,
 * and BigToe/SmallToe/Heel foot geometry) on top of CameraX PreviewView or Video Studio preview.
 * Delegates to the shared Zero-GC native-Canvas [SkeletonStyleRenderer] ([UI-14]) with zero
 * per-frame allocations inside Compose `Canvas` for 1:1 parity across Live, Studio, and MP4 export.
 */
@Composable
fun PoseOverlay(
    poseFrame: PoseFrame?,
    isAirborne: Boolean,
    modifier: Modifier = Modifier,
    minConfidence: Float = 0.5f,
    fitCenter: Boolean = true,
    skeletonStyle: SkeletonStyle = SkeletonStyle.PRO_WIREFRAME,
    signatureGender: SignatureGender = SignatureGender.AUTO,
    isLiveFrontCamera: Boolean = true,
    isAsymmetryOrTripAlert: Boolean = false,
    hologramOpacity: Float = SkeletonCoordinateMapper.HOLOGRAM_AVATAR_OPACITY
) {
    val renderer = remember { SkeletonStyleRenderer() }
    val destRect = remember { RectF() }

    Canvas(modifier = modifier.fillMaxSize()) {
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
                hologramOpacity = hologramOpacity,
                signatureGender = signatureGender
            )
        }
    }
}

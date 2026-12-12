package com.jumpropeai.ai.pose

import android.util.Log
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.pose.PoseDetection
import com.google.mlkit.vision.pose.PoseDetector
import com.google.mlkit.vision.pose.defaults.PoseDetectorOptions
import com.jumpropeai.ai.PoseFrame
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * AI Engine v18.1 - Live Camera & Video Studio Fast Pose Provider (ML Kit Pose Fast, STREAM_MODE).
 *
 * Accepts native CameraX MediaImage or Video Studio NV21 zero-copy without Bitmap allocation,
 * recovering 24-30 FPS Live Camera and <= 0.6x Studio Fast on Helio G85.
 */
class MlKitFastPoseProvider : PoseProvider {

    companion object {
        private const val TAG = "MlKitFastPoseProvider"
        private const val AWAIT_TIMEOUT_MS = 400L
    }

    override val capabilities: PoseCapabilities = PoseCapabilities(
        hasFootTriangle = true,
        hasWorld3D = false,
        maxFpsTarget = 30,
        backendName = "MLKIT_FAST_NV21"
    )

    private val detector: PoseDetector = PoseDetection.getClient(
        PoseDetectorOptions.Builder()
            .setDetectorMode(PoseDetectorOptions.STREAM_MODE)
            .build()
    )

    private val closed = AtomicBoolean(false)
    private val detectorLock = Any()

    override fun detect(frame: FrameInput): PoseFrame {
        val tsMs = frame.timestampNs / 1_000_000L
        synchronized(detectorLock) {
            if (closed.get()) {
                return PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, capabilities)
            }

            val t0 = System.nanoTime()
            return try {
                val inputImage = when {
                    frame.mediaImage != null -> InputImage.fromMediaImage(frame.mediaImage, frame.rotationDegrees)
                    frame.nv21 != null -> InputImage.fromByteArray(
                        frame.nv21,
                        frame.rawWidth,
                        frame.rawHeight,
                        frame.rotationDegrees,
                        InputImage.IMAGE_FORMAT_NV21
                    )
                    frame.bitmap != null -> InputImage.fromBitmap(frame.bitmap, frame.rotationDegrees)
                    else -> return PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, capabilities)
                }

                val pose = Tasks.await(detector.process(inputImage), AWAIT_TIMEOUT_MS, TimeUnit.MILLISECONDS)
                val dtMs = (System.nanoTime() - t0) / 1_000_000f
                MlKitLandmarkMapper.mapPoseToPoseFrame(
                    pose = pose,
                    timestampMs = tsMs,
                    imageWidth = frame.width,
                    imageHeight = frame.height,
                    isMirrored = frame.isMirrored,
                    capabilities = capabilities,
                    inferenceMs = dtMs
                )
            } catch (e: InterruptedException) {
                Thread.currentThread().interrupt()
                val dtMs = (System.nanoTime() - t0) / 1_000_000f
                Log.w(TAG, "ML Kit Fast pose detect interrupted (${dtMs}ms): ${e.message}")
                PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, capabilities, false, dtMs)
            } catch (e: Exception) {
                val dtMs = (System.nanoTime() - t0) / 1_000_000f
                Log.w(TAG, "ML Kit Fast pose detect failed/timed out (${dtMs}ms): ${e.javaClass.simpleName}: ${e.message}")
                PoseFrame(emptyMap(), tsMs, frame.width, frame.height, frame.isMirrored, capabilities, false, dtMs)
            }
        }
    }

    override fun close() {
        synchronized(detectorLock) {
            if (closed.compareAndSet(false, true)) {
                runCatching { detector.close() }
            }
        }
    }
}

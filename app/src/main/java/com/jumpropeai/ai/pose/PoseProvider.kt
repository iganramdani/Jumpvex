package com.jumpropeai.ai.pose

import android.graphics.Bitmap
import com.jumpropeai.ai.PoseFrame
import java.util.concurrent.locks.ReentrantLock

enum class ExecutionTier {
    LIVE_REALTIME,
    STUDIO_MAX_ACCURACY
}

data class PoseCapabilities(
    val hasFootTriangle: Boolean,
    val hasWorld3D: Boolean,
    val maxFpsTarget: Int,
    val backendName: String
) {
    companion object {
        val DEFAULT = PoseCapabilities(
            hasFootTriangle = true,
            hasWorld3D = true,
            maxFpsTarget = 30,
            backendName = "MEDIAPIPE_LITE_CPU"
        )
    }
}

/**
 * Zero-copy frame container carrying upright RGB Bitmap (for MediaPipe/ONNX Pose) alongside
 * optional raw NV21 Y-plane luma buffer (for zero-GC OpticalRopeTracker).
 */
data class FrameInput(
    val timestampNs: Long,
    val width: Int,
    val height: Int,
    val rotationDegrees: Int,
    val isMirrored: Boolean,
    val bitmap: Bitmap,
    val nv21: ByteArray? = null,
    val rawWidth: Int = width,
    val rawHeight: Int = height
)

interface PoseProvider : AutoCloseable {
    val capabilities: PoseCapabilities
    fun detect(frame: FrameInput): PoseFrame
}

/**
 * Process-wide native runtime exclusivity guard.
 *
 * Scoped to native ML resources (Live MediaPipe vs. Studio Pose / Studio ONNX) rather than
 * `AiEngineSession` so 2-player `SplitBattleArenaEngine` can run two concurrent pure-Kotlin
 * `AiEngineSession` instances while guaranteeing Live and Studio native buffers never overlap.
 */
object NativeRuntimeGuard {
    private val lock = ReentrantLock()

    @Volatile
    var activeOwner: String? = null
        private set

    fun acquire(owner: String) {
        lock.lock()
        activeOwner = owner
    }

    fun release(owner: String) {
        if (lock.isHeldByCurrentThread) {
            if (activeOwner == owner) activeOwner = null
            lock.unlock()
        }
    }

    inline fun <T> withNativeLock(owner: String, block: () -> T): T {
        acquire(owner)
        return try {
            block()
        } finally {
            release(owner)
        }
    }
}

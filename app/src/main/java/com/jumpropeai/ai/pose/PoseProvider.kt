package com.jumpropeai.ai.pose

import android.graphics.Bitmap
import com.jumpropeai.ai.PoseFrame
import java.util.concurrent.locks.ReentrantLock

import android.media.Image

enum class ExecutionTier {
    LIVE_REALTIME,
    STUDIO_MAX_ACCURACY
}

data class PoseCapabilities(
    val hasFootTriangle: Boolean,
    val hasWorld3D: Boolean,
    val maxFpsTarget: Int,
    val backendName: String,
    val fallbackReason: String? = null
) {
    companion object {
        val DEFAULT = PoseCapabilities(
            hasFootTriangle = true,
            hasWorld3D = false,
            maxFpsTarget = 30,
            backendName = "UNKNOWN"
        )
    }
}

/**
 * Zero-copy frame container supporting native CameraX `MediaImage`, Video Studio `NV21`,
 * and `Bitmap` (for MediaPipe Full Heavy VAR or smoke tests).
 * `width` and `height` always represent upright effective dimensions (`effW`, `effH`).
 */
data class FrameInput(
    val timestampNs: Long,
    val width: Int,
    val height: Int,
    val rotationDegrees: Int,
    val isMirrored: Boolean,
    val bitmap: Bitmap? = null,
    val nv21: ByteArray? = null,
    val rawWidth: Int = width,
    val rawHeight: Int = height,
    val mediaImage: Image? = null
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
    private val ownerStack = ArrayDeque<String>(4)

    @Volatile
    var activeOwner: String? = null
        private set

    fun acquire(owner: String) {
        lock.lock()
        ownerStack.addLast(owner)
        activeOwner = owner
    }

    fun tryAcquire(owner: String): Boolean {
        if (!lock.tryLock()) return false
        ownerStack.addLast(owner)
        activeOwner = owner
        return true
    }

    fun release(owner: String) {
        if (lock.isHeldByCurrentThread) {
            if (lock.holdCount <= 1) {
                ownerStack.clear()
                activeOwner = null
            } else {
                val idx = ownerStack.lastIndexOf(owner)
                if (idx >= 0) {
                    ownerStack.removeAt(idx)
                } else if (ownerStack.isNotEmpty()) {
                    ownerStack.removeLast()
                }
                activeOwner = ownerStack.lastOrNull()
            }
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

    inline fun <T> tryWithNativeLock(owner: String, block: () -> T): T? {
        if (!tryAcquire(owner)) return null
        return try {
            block()
        } finally {
            release(owner)
        }
    }
}

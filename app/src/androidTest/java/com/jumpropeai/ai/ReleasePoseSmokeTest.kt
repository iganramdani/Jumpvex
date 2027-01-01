package com.jumpropeai.ai

import android.graphics.Bitmap
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.jumpropeai.ai.pose.FrameInput
import com.jumpropeai.ai.pose.NativeRuntimeGuard
import com.jumpropeai.ai.pose.RtmPoseOnnxProvider
import com.jumpropeai.ai.signal.FeatureFrame
import com.jumpropeai.ai.temporal.LiveCausalJvx8Core
import com.jumpropeai.ai.temporal.StudioOnnxTemporalCore
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * On-device pre-release smoke test (`./gradlew connectedReleaseAndroidTest` on arm64-v8a).
 * Verifies unified RTMPose ONNX (Halpe26), sequential Studio ONNX Runtime lifecycle,
 * and JVX8 load cleanly in a minified release APK with zero mmap/noCompress/libc++_shared.so errors.
 */
@RunWith(AndroidJUnit4::class)
class ReleasePoseSmokeTest {

    @Test
    fun liveAndSequentialStudioBackendsInstantiateWithoutNativeErrors() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val bmp = Bitmap.createBitmap(256, 256, Bitmap.Config.ARGB_8888)
        val input = FrameInput(1_000_000_000L, 256, 256, 0, false, bmp)

        // 1. Unified RTMPose ONNX + JVX8
        NativeRuntimeGuard.withNativeLock("SMOKE_LIVE_RTMPOSE") {
            RtmPoseOnnxProvider(ctx).use { livePose ->
                val pf = livePose.detect(input)
                assertTrue(pf.capabilities.backendName.startsWith("RTMPOSE_"))
            }
        }
        ctx.assets.open("models/live_causal_v18.jvxmodel").use { stream ->
            val jvx8 = LiveCausalJvx8Core.fromStream(stream, failLoudOnError = true)
            assertTrue(jvx8.loadStatus.loaded)
        }

        // 2. Strict Sequential Studio Lifecycle: RTMPose close() BEFORE Studio ONNX open()
        NativeRuntimeGuard.withNativeLock("SMOKE_STUDIO_RTMPOSE") {
            RtmPoseOnnxProvider(ctx).use { studioPose ->
                val pf = studioPose.detect(input)
                assertTrue(pf.capabilities.backendName.startsWith("RTMPOSE_"))
            }
        }
        NativeRuntimeGuard.withNativeLock("SMOKE_STUDIO_ONNX") {
            ctx.assets.open("models/studio_temporal_v18.onnx").use { stream ->
                StudioOnnxTemporalCore.fromStream(stream, failLoudOnError = true).use { onnx ->
                    assertTrue(onnx.loadStatus.loaded)
                    val out = onnx.analyzeSequence(
                        List(16) { i -> FeatureFrame(i * 33L, FloatArray(FeatureFrame.NUM_CHANNELS), 120f, 140f, 0.9f, false, true) }
                    )
                    assertTrue(out.size == 16)
                }
            }
        }
        bmp.recycle()
    }
}

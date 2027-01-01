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

        // 1. Unified RTMPose ONNX + Active Live JVX10 (live_causal_v22.jvxmodel)
        NativeRuntimeGuard.withNativeLock("SMOKE_LIVE_RTMPOSE") {
            RtmPoseOnnxProvider(ctx).use { livePose ->
                val pf = livePose.detect(input)
                assertTrue(pf.capabilities.backendName.startsWith("RTMPOSE_"))
            }
        }
        val liveCore = com.jumpropeai.ai.temporal.LiveTemporalLoader.loadBestLiveCore(
            openAsset = { path -> runCatching { ctx.assets.open(path) }.getOrNull() },
            failLoudOnError = true
        )
        assertTrue(liveCore.loadStatus.loaded)

        // 2. Strict Sequential Studio Lifecycle: RTMPose close() BEFORE Studio ONNX open()
        NativeRuntimeGuard.withNativeLock("SMOKE_STUDIO_RTMPOSE") {
            RtmPoseOnnxProvider(ctx).use { studioPose ->
                val pf = studioPose.detect(input)
                assertTrue(pf.capabilities.backendName.startsWith("RTMPOSE_"))
            }
        }
        val meta = ctx.assets.open("models/model_meta.json").use {
            com.jumpropeai.ai.temporal.ModelCalibrationMeta.fromStream(it)
        }
        NativeRuntimeGuard.withNativeLock("SMOKE_STUDIO_ONNX") {
            ctx.assets.open("models/studio_ensemble_v20.onnx").use { stream ->
                StudioOnnxTemporalCore.fromStreamWithMeta(
                    stream = stream,
                    calibrationMeta = meta,
                    modelId = "studio_ensemble_v20.onnx",
                    failLoudOnError = true
                ).use { onnx ->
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

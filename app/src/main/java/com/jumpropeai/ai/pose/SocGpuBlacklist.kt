package com.jumpropeai.ai.pose

import android.os.Build
import java.util.Locale

data class GpuPolicyDecision(
    val forceCpuXnnpack: Boolean,
    val reason: String? = null
)

/**
 * [SIG-07] Hardware-level GPU delegate circuit breaker.
 *
 * Legacy mobile GPUs (Mali-T/G5x/G7x, Adreno 3xx/4xx/5xx/610/612, PowerVR GE8/GM9)
 * and entry-level MediaTek Helio SoCs stall for seconds on OpenGL/OpenCL shader compilation
 * or fail silently on MediaPipe GPU buffers. Routing them directly to XNNPACK CPU avoids
 * cold-start stalls and black-screen inference hangs.
 */
object SocGpuBlacklist {

    private val SOC_HARDWARE_REGEX = Regex(
        """\b(?:mt6761|mt6762|mt6765|mt6768|mt6769|helio\s+g80|helio\s+g85|helio\s+p35)\b"""
    )

    private val RENDERER_BLACKLIST_REGEX = Regex(
        """\b(?:mali-(?:t7|t8|400|450|g51|g52|g71|g72)(?!\d)|adreno\s+(?:3\d\d|4\d\d|5\d\d|610|612)(?!\d)|powervr\s+(?:ge8|gm9))"""
    )

    private val TM_PAREN_REGEX = Regex("""\((?:tm|r|c)\)""")
    private val MULTI_SPACE_REGEX = Regex("""\s+""")

    fun evaluate(
        hardware: String,
        board: String,
        socModel: String,
        renderer: String,
        sdkInt: Int
    ): GpuPolicyDecision {
        if (sdkInt in 1..27) {
            return GpuPolicyDecision(
                forceCpuXnnpack = true,
                reason = "sdk_below_28:$sdkInt"
            )
        }

        val combinedHardware = "$hardware $board $socModel"
            .lowercase(Locale.US)
            .replace(MULTI_SPACE_REGEX, " ")
            .trim()
        SOC_HARDWARE_REGEX.find(combinedHardware)?.let { match ->
            return GpuPolicyDecision(
                forceCpuXnnpack = true,
                reason = "soc_blacklist:${match.value}"
            )
        }

        val normRenderer = renderer
            .lowercase(Locale.US)
            .replace(TM_PAREN_REGEX, " ")
            .replace(MULTI_SPACE_REGEX, " ")
            .trim()
        RENDERER_BLACKLIST_REGEX.find(normRenderer)?.let { match ->
            return GpuPolicyDecision(
                forceCpuXnnpack = true,
                reason = "gpu_renderer_blacklist:${match.value}"
            )
        }

        return GpuPolicyDecision(forceCpuXnnpack = false, reason = null)
    }

    fun evaluateCurrentDevice(renderer: String = ""): GpuPolicyDecision {
        val sdkInt = runCatching { Build.VERSION.SDK_INT }.getOrDefault(0)
        val hardware = runCatching { Build.HARDWARE }.getOrNull().orEmpty()
        val board = runCatching { Build.BOARD }.getOrNull().orEmpty()
        val socModel = if (sdkInt >= 31) {
            runCatching { Build.SOC_MODEL }.getOrNull().orEmpty()
        } else {
            ""
        }
        return evaluate(
            hardware = hardware,
            board = board,
            socModel = socModel,
            renderer = renderer,
            sdkInt = sdkInt
        )
    }
}

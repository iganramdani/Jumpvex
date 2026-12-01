package com.jumpropeai.ai.pose

import android.content.Context

enum class PoseProfile {
    LIVE_FAST,
    STUDIO_FAST,
    STUDIO_HEAVY_VAR
}

object PoseProviderFactory {
    fun create(context: Context, profile: PoseProfile): PoseProvider = when (profile) {
        PoseProfile.LIVE_FAST,
        PoseProfile.STUDIO_FAST -> MlKitFastPoseProvider()
        PoseProfile.STUDIO_HEAVY_VAR -> StudioPoseProvider(context)
    }
}

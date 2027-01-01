# Keep ONNX Runtime JNI bindings & stack-trace attributes
-keepattributes SourceFile,LineNumberTable
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# Keep CameraX & Media3 Transformer reflective hooks
-keep class androidx.camera.** { *; }
-keep class androidx.media3.** { *; }
-dontwarn androidx.media3.**

# Keep Jumpvex data models & enums serialized to SharedPreferences / JSON
-keep class com.jumpropeai.data.** { *; }
-keep class com.jumpropeai.workout.** { *; }
-keep class com.jumpropeai.metrics.RopeType { *; }
-keep class com.jumpropeai.ai.KineticMove { *; }
-keep class com.jumpropeai.ai.BodyLandmark { *; }

# Rust exports Java_com_jumpropeai_nativebridge_JumpvexNativeBridge_* symbols by name.
-keep,includedescriptorclasses class com.jumpropeai.nativebridge.JumpvexNativeBridge {
    native <methods>;
}

# Keep Jumpvex JVX8/JVX9/ONNX temporal loaders and calibration metadata
-keep class com.jumpropeai.ai.temporal.** { *; }
# Keep Block A/C ONNX pose provider & factorized freestyle trick models
-keep class com.jumpropeai.ai.pose.RtmPoseOnnxProvider { *; }
-keep class com.jumpropeai.ai.trick.** { *; }

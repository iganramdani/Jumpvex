# Keep MediaPipe Tasks Vision & ONNX Runtime JNI bindings (AI Engine v18)
-keep class com.google.mediapipe.** { *; }
-dontwarn com.google.mediapipe.**
-dontwarn javax.lang.model.**
-dontwarn com.google.auto.value.**
-dontwarn autovalue.shaded.**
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
-keep class com.jumpropeai.ai.trick.KineticMove { *; }

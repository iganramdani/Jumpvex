import java.util.Properties
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.jumpropeai"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.jumpropeai"
        minSdk = 24
        targetSdk = 35
        versionCode = 52
        versionName = "9.0.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // AI Engine v18.1: 64-bit ARM only (Redmi Note 9 Helio G85 & modern Android devices)
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    androidResources {
        noCompress += listOf("task", "tflite", "onnx", "jvxmodel", "jvx8", "jvx9", "jvx10")
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
            pickFirsts += "**/libc++_shared.so"
        }
    }

    val localProps = Properties().apply {
        val f = rootProject.file("local.properties")
        if (f.exists()) f.inputStream().use { load(it) }
    }
    fun signingProp(name: String): String? =
        System.getenv(name)?.takeIf { it.isNotBlank() }
            ?: localProps.getProperty(name)?.takeIf { it.isNotBlank() }

    val keystorePath = signingProp("SIGNING_KEYSTORE_PATH")
    val keystorePassword = signingProp("SIGNING_KEYSTORE_PASSWORD")
    val keyAliasName = signingProp("SIGNING_KEY_ALIAS")
    val keyAliasPassword = signingProp("SIGNING_KEY_PASSWORD")
    val releaseKeystoreFile = keystorePath?.let { file(it) }
    val hasReleaseKeystore = releaseKeystoreFile != null &&
        releaseKeystoreFile.exists() &&
        !keystorePassword.isNullOrBlank() &&
        !keyAliasName.isNullOrBlank() &&
        !keyAliasPassword.isNullOrBlank()
    val ossKeystoreFile = file("jumpvex-oss.jks")

    signingConfigs {
        if (hasReleaseKeystore && releaseKeystoreFile != null) {
            create("release") {
                storeFile = releaseKeystoreFile
                storePassword = keystorePassword
                keyAlias = keyAliasName
                keyPassword = keyAliasPassword
            }
        }
        if (ossKeystoreFile.exists()) {
            create("ossBenchmark") {
                storeFile = ossKeystoreFile
                storePassword = "jumpvex-oss-signing-key"
                keyAlias = "jumpvex-oss"
                keyPassword = "jumpvex-oss-signing-key"
            }
        }
    }

    buildTypes {
        debug {
            // Distinct package ID so Debug & Release APKs can coexist without package conflict
            applicationIdSuffix = ".debug"
            versionNameSuffix = "-debug"
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            signingConfig = when {
                hasReleaseKeystore -> signingConfigs.getByName("release")
                ossKeystoreFile.exists() -> signingConfigs.getByName("ossBenchmark")
                else -> null
            }
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
        create("devRelease") {
            initWith(getByName("release"))
            applicationIdSuffix = ".dev"
            versionNameSuffix = "-dev"
            signingConfig = when {
                hasReleaseKeystore -> signingConfigs.getByName("release")
                ossKeystoreFile.exists() -> signingConfigs.getByName("ossBenchmark")
                else -> signingConfigs.getByName("debug")
            }
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
                "proguard-devrelease.pro"
            )
            matchingFallbacks += listOf("release")
        }
        create("ossBenchmark") {
            initWith(getByName("release"))
            applicationIdSuffix = ".bench"
            versionNameSuffix = "-bench"
            signingConfig = if (ossKeystoreFile.exists()) {
                signingConfigs.getByName("ossBenchmark")
            } else {
                signingConfigs.getByName("debug")
            }
            matchingFallbacks += listOf("release")
        }
    }

    sourceSets {
        getByName("debug").java.srcDir("src/devBlackbox/java")
        getByName("devRelease").java.srcDir("src/devBlackbox/java")
        getByName("ossBenchmark").java.srcDir("src/release/java")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2024.10.01")
    implementation(composeBom)
    androidTestImplementation(composeBom)

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.activity:activity-compose:1.9.3")

    // Jetpack Compose
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")

    // CameraX
    val cameraxVersion = "1.4.0"
    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.camera:camera-view:$cameraxVersion")

    // AI Engine v18.1: Hybrid Pose Backbone (ML Kit Fast NV21 for Live/Studio Fast + MediaPipe Full 9 MB for Heavy VAR)
    implementation("com.google.mlkit:pose-detection:18.0.0-beta5")
    implementation("com.google.mediapipe:tasks-vision:0.10.14")
    val onnxRuntimeVersion = "1.19.2"
    implementation("com.microsoft.onnxruntime:onnxruntime-android:$onnxRuntimeVersion")
    testImplementation("com.microsoft.onnxruntime:onnxruntime:$onnxRuntimeVersion")

    // Media3 Transformer (hardware-accelerated video watermark export)
    val media3Version = "1.4.1"
    implementation("androidx.media3:media3-transformer:$media3Version")
    implementation("androidx.media3:media3-effect:$media3Version")
    implementation("androidx.media3:media3-common:$media3Version")
    implementation("androidx.media3:media3-exoplayer:$media3Version")

    // Coroutines
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")

    // Testing
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.6.1")
    androidTestImplementation("androidx.compose.ui:ui-test-junit4")
    debugImplementation("androidx.compose.ui:ui-tooling")
    debugImplementation("androidx.compose.ui:ui-test-manifest")
}

val buildRustCoreArm64 by tasks.registering(Exec::class) {
    workingDir = file("src/main/rust")
    inputs.dir("src/main/rust/src")
    inputs.file("src/main/rust/Cargo.toml")
    inputs.file("src/main/rust/Cargo.lock")
    outputs.file("src/main/jniLibs/arm64-v8a/libjumpvex_core.so")
    onlyIf {
        val pathEnv = System.getenv("PATH") ?: ""
        val hasCargoNdk = pathEnv.split(File.pathSeparator).any { dir ->
            File(dir, "cargo-ndk").exists() || File(dir, "cargo-ndk.exe").exists()
        }
        val hasNdk = !System.getenv("ANDROID_NDK_HOME").isNullOrBlank() ||
            runCatching { android.ndkDirectory.exists() }.getOrDefault(false)
        hasCargoNdk && hasNdk
    }
    environment(
        "RUSTFLAGS",
        "-C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-z,relro,-z,now -C target-feature=+neon,+fp-armv8"
    )
    commandLine(
        "cargo", "ndk",
        "-t", "arm64-v8a",
        "-p", "24",
        "-o", "../jniLibs",
        "build", "--release", "--features", "android"
    )
}

tasks.matching { it.name.startsWith("merge") && it.name.endsWith("JniLibFolders") }.configureEach {
    dependsOn(buildRustCoreArm64)
}

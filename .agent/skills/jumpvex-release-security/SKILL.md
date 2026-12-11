---
name: jumpvex-release-security
description: Enforce Jumpvex R8/ProGuard keep rules, arm64-v8a ABI and Rust NDK packaging, APK signing validation, and strict Git secret hygiene. Use whenever editing proguard-rules.pro, build.gradle.kts, Rust release configs, or preparing assembleRelease and GitHub Releases.
---
# Jumpvex Release Security and Packaging

Prevent release-only R8 crashes, missing native libraries, broken APK signatures, and accidental secret leaks.

## When to Use

- Editing `app/proguard-rules.pro`, `app/build.gradle.kts`, `app/src/main/rust/Cargo.toml`, or preparing `assembleRelease` / GitHub Releases.

## Steps

1. **Verify R8/ProGuard Keep Rules:** Ensure `app/proguard-rules.pro` keeps `ai.onnxruntime.**`, `com.google.mediapipe.**`, `com.google.mlkit.**`, `androidx.media3.**`, `JumpvexNativeBridge { native <methods>; }`, and serialized model/data classes (`JVX8`/`JVX9` loaders).
2. **Verify Rust NDK and ABI Packaging:** Build `libjumpvex_core.so` for `arm64-v8a` with `lto = "fat"` and `strip = "symbols"`, and verify `lib/arm64-v8a/` is bundled in the release APK.
3. **Validate APK Signing:** Verify release APKs against `app/jumpvex-oss.jks` via `apksigner verify` or Gradle signing report.
4. **Enforce Git Secret Hygiene:** Stage explicit file paths only (`git add <file>`, never `git add .` or `git add -A`) and never commit untracked `.jks` files, `keystore.properties`, `local.properties`, API keys, or raw video datasets.

## Gotchas

- **Release-only `UnsatisfiedLinkError`:** Missing JNI or ONNX keep rules pass `assembleDebug` and crash only in `assembleRelease`; always audit `proguard-rules.pro` before tagging.

## Promoted Fixes
- [SIG-08] .jvxfix active-learning export must slice strictly to +-1.5s (zero video/PII) and require userConsentConfirmed == true.
- [UI-04] rPPG scanner must enforce a 15s torch auto-off safety timer.

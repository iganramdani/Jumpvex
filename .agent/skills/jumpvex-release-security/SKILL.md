---
name: jumpvex-release-security
description: R8/ProGuard keep rules, ABI verification, APK signing validation, and Git secret hygiene for Jumpvex releases.
---

# Jumpvex Release Security & Packaging Skill

## Mandatory R8 / ProGuard Keep Rules (`assembleRelease`)
Verify `app/proguard-rules.pro` protects JNI/reflection entry points before building `assembleRelease`:
- **ONNX Runtime:** `-keep class ai.onnxruntime.** { *; }`
- **MediaPipe:** `-keep class com.google.mediapipe.** { *; }`
- **JNI/Rust bridges:** `-keepclasseswithmembernames class * { native <methods>; }` (prevents `UnsatisfiedLinkError` in `assembleRelease`)
- **JVX8/JVX9 Binary Model Loaders:** Preserve binary reader classes and native/buffer structs used to deserialize `*.jvx8` / `*.jvx9` weights.

## ABI & Signing Verification
- **ABI Target:** Verify release APK contains `arm64-v8a` native libraries (`lib/arm64-v8a/`) for Redmi Note 9 / Helio G85 baseline.
- **Signing Validation:** Validate release APK signature against `jumpvex-oss.jks` (`apksigner verify` or Gradle signing report).
- **Rust NDK Build Parity:** When `app/src/main/rust` is active, ensure `cargo-ndk -t arm64-v8a -o app/src/main/jniLibs build --release` runs before `assembleRelease` (and in GitHub Actions CI) with `lto = "fat"` and `strip = "symbols"` so `lib/arm64-v8a/libjumpvex_core.so` is bundled and signed cleanly with `jumpvex-oss.jks` for **GitHub Releases** distribution.

## Git & Secret Hygiene (Non-Negotiable)
- **Strict Ban on Staging Secrets:** NEVER stage untracked `.jks` files (except tracked `app/jumpvex-oss.jks`), `keystore.properties`, `local.properties`, or raw video datasets.
- Always stage explicit file paths (`git add <file>`), never `git add .` or `git add -A`.

## Promoted Fixes
- [SIG-08]: .jvxfix active-learning export MUST slice strictly to +-1.5s (20-ch GZIP ~3 KB, zero video/face/PII) and require userConsentConfirmed == true before write/share.
- [UI-04]: rPPG scanner must enforce 15s torch auto-off safety timer and real-time red->amber->green signal stability indicator.

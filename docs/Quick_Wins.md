# Quick Wins Engine v19 — Jumpvex AI, Native Rust DSP, UI/UX & Repo Roadmap

Dokumen prioritas peningkatan **Jumpvex AI Engine v19**, **Native Rust DSP (`libjumpvex_core.so` + `PyO3`)**, **UI/UX Android**, dan **Repositori GitHub** berdasarkan audit teknis menyeluruh, aturan `.agent/`, dan hasil pengujian nyata di perangkat (`v8.3.2`).

> **Authoritative Guardrails:** Setiap perubahan wajib mematuhi `.agent/rules/01-jumpvex-core.md`, `.agent/rules/02-anti-false-positive.md`, `.agent/rules/05-advance-edge-architecture.md`, dan `.agent/MEMORY.md` (Zero-GC camera hot paths, 20-channel schema parity, `RUST_PANIC_SAFE`, `16 KB ELF page alignment`, dan batas termal MediaTek Helio G85).

---

## Release Gate Metrics (Kriteria Lulus Rilis v19)

Sebelum Engine v19 dinyatakan siap rilis ke publik via **GitHub Releases** (`arm64-v8a`, `jumpvex-oss.jks` + `SHA256SUMS.txt`), seluruh kriteria berikut wajib terpenuhi:
- **Strict Accuracy & Anti-Ghost Gate (Realistic Production Targets v20/v21):** Grouped-CV OOF Promotion Gate **`>= 80.0%` Strict** (`Neg FP <= 5`, `threshold <= 0.85`); Strict Hold-Out Release Gate (`[AI-04]`, 21 video baru) **`>= 85.0%` Strict** (`Total Neg FP <= 3`, `threshold <= 0.85`).
- **Volume & Strict Accuracy (115-Video Benchmark):** Studio terjaga di **`>= 99.5% Vol` / `>= 98.5% Strict`**; Live terjaga di **`>= 99.5% Vol` / `>= 94.0% Strict`** (nol regresi akibat `[AI-01]` Keypoint Dropout atau `[AI-06]` Audio Split).
- **False Positive Ceiling (Anti-Ghost Jump Gate):**
  - **`0 false jumps`** pada skenario *standing rope twirl* / ayunan tangan tanpa lompatan (*vertical ankle lift* `< 1.5 cm`).
  - **`<= 1 false jump` per video** pada segmen non-latihan (berdiri diam, berjalan, mengambil/menaruh HP di lantai, atau minum air) serta saat tersandung (*trip*).
- **Latensi & Termal (`arm64-v8a` / Redmi Note 9 Helio G85):** Live `RealtimeFactor <= 0.80x` (`pose_ms <= 35 ms`), tanpa *thermal crash* selama sesi **IJRU 3-Minute Endurance**.
- **Thermal FPS Telemetry:** Selama 3 menit penuh, penurunan FPS akibat *thermal throttling* `<= 15%` dan FPS minimal `>= 25` (UI sekunder di-throttle ke `10–15 Hz` saat `>= THERMAL_STATUS_MODERATE`, grid AI tetap `33.3 ms`).
- **Automated `.agent` & Rust Verification Gates:**
  - `cargo test --manifest-path app/src/main/rust/Cargo.toml` -> `100% PASS` & nol `unwrap()` / `expect()` pada batas JNI (`RUST_PANIC_SAFE`).
  - `python3 .agent/scripts/check_zero_gc.py` -> `ZERO-GC PASS`
  - `python3 .agent/scripts/verify_schema_parity.py` -> `SCHEMA PARITY PASS` (20 channels Kotlin/Rust <-> Python)
  - `bash .agent/scripts/verify_gradle.sh "<filter>"` -> `VERIFY_GRADLE PASS` (`tests_run > 0, failures == 0`)
  - `python3 training/vm_pipeline/export_and_verify.py --check` -> `VERIFIED OK` (`atol <= 1e-4`)
- **Zero Crash / Fallback Aman:** Uji khusus pada perangkat **Camera2 `LEGACY`** (`INFO_SUPPORTED_HARDWARE_LEVEL`) agar batas shutter speed 1/100s (`[CAM-03]`) fallback mulus ke Auto-AE tanpa *crash* kamera.

---

## Urutan Eksekusi Berdasarkan Dependensi (Fase 1 -> Fase 3)

- **Fase 1 — Pondasi Waktu, Data & Stabilitas:**
  - [x] `[SIG-02]` Sinkronisasi Jam Tunggal (`MonotonicClockSync.kt` — `elapsedRealtimeNanos` + `AudioRecord.getTimestamp()` + `ImageProxy.imageInfo.timestamp`)
  - [x] `[AI-03]` Kompensasi Frame Drop Kamera dengan `dt` Aktual & Resampling `33.3 ms` (`KinematicSignalExtractor.kt`)
  - [x] `[SIG-04]` Kalibrasi Skala Fisik Head-to-Ankle, Camera Pitch & Framing Distance Warning (`PhysicalScaleCalibrator.kt`)
  - [x] `[AI-04]` Strict Hold-Out Test Set *(21 video + klip negatif non-lompatan, leak guard & Release Gate verifier `eval_holdout.py` aktif di CI)*

- **Fase 2 — Ekstraksi Fitur, Rust DSP & Model v19:**
  - [x] **`[SIG-01]`** One-Euro Filter pada Keypoint Kaki *(bergantung pada `[AI-03]`)*
  - [x] **`[CAM-02]`** Deteksi Trip & Tolak False Positive Berbasis Jerk Analysis *(bergantung pada `[AI-03]` & `[SIG-01]`)*
  - [x] **`[AI-02]`** Cross-Modal Gating & Kinematic Phase Lock *(bergantung pada `[SIG-04]`, `[SIG-01]`, `[CAM-02]`)*
  - [x] **`[AI-06]`** Sub-Band Audio Split (60–250 Hz vs 2.5–8 kHz) & HPSS 9–11 Frame di **Rust (`libjumpvex_core.so`)**
  - [x] **`[AI-01]`** Keypoint Dropout & Negative-Class Augmentation (`training/vm_pipeline/train_v18.py`)
  - [x] **`[AI-05]`** Mixed-Backbone Training (ML Kit + MediaPipe 115 video) -> Retrain & Evaluasi via **GitHub Actions (`.github/workflows/train-model.yml`) / Google Colab T4 GPU**

- **Fase 3 — Presisi Sub-Frame, Rust Optical Rope, UI/UX & Repo:**
  - [x] **`[CAM-01]`** Dynamic ROI Tumit + Temporal Differencing di **Rust (`libjumpvex_core.so`)**
  - [x] **`[CAM-04]`** Luma & Edge-Contrast Gate *(Luma/Contrast Gate complete; 5–10 extreme scenario videos tracked under `[AI-04]`)*
  - [x] **`[CAM-05]`** Parabolic Peak Interpolation (Presisi Sub-Frame & `Rope-to-Landing ms`)
  - [x] **`[SIG-03]`** High-Pass Wind Filter 80 Hz + Adaptive Noise Floor
  - [x] **`[SIG-05]`** Bluetooth Audio Latency Compensation (`-150 ms`)
  - [x] **`[SIG-06]`** Bilateral Asymmetry Index
  - [x] **`[SIG-07]`** Reusable `OrtSession`, Sidecar Telemetry Cache & SoC GPU Blacklist
  - [x] **`[SIG-08]`** Active Learning Anonim
  - [x] **`[UI-01..09]`** Pembenahan UI/UX, 3D Rope Phase Arc, Skeleton/Studio/Export HUD, WakeLock & Core-First UX *(Semua item `[UI-01..09]` selesai)*
  - [x] **`[REPO-01..04]`** Piramida Terbalik `README.md`, Web Telemetry Lab Demo & Rilis GitHub Releases *(Semua item `[REPO-01..04]` selesai)*
  - [x] *(v20)* **`[CAM-03]`** Camera2Interop (60 FPS IJRU + Shutter 1/100s)
  - [ ] *(v20)* **`[AI-08]`** & **`[AI-09]`** Engine v20 Reconstruction (`JVX9` GRU + Balanced Multi-Scale TCN & Grouped CV Release Gate)
  - [x] *(v20)* **`[AI-10]`** Android AI Runtime Bridge Unification, Live `ch19` Y-Plane Wiring & `JVX9`/Calibration Parity *(bergantung pada `[AI-09]`, `[CAM-01]`, `[AI-06]`)*
  - [ ] *(v20)* **`[SIG-09]`** Android Sensor Layer Hardening (Camera2 `lowLight` & FPS Fix, Android 12+ IMU Safe Rate, Audio JNI Race & `UNPROCESSED` Source, Live Gravity Calibrator, Camera-Flip Optical Reset & `PERFORMANCE` Preview)
  - [x] *(v20)* **`[UI-10]`** Jumpvex Signature Telemetry Export & Single-Identity Watermark Overhaul (Hapus 5 template lama -> 1 `JUMPVEX_SIGNATURE` Deep Midnight `#0D1321` + Ice Mint `#2EE59D`, 5s Splits, Speed Sparkline, Rhythm %, On-Pace & Final Score Card)

---

## 1. Quick Wins AI & Training (`[AI-*]`)

- [x] **`[AI-01]` Keypoint Dropout & Negative-Class Augmentation (Cloud Trainer):** Tambahkan *random ankle/foot keypoint dropout* serta sampel negatif keras (*arm swing*, berjalan, membungkuk) pada `apply_biomechanical_augment()` di [`train_v18.py`](../training/vm_pipeline/train_v18.py) agar model tetap akurat saat kaki tertutup celana longgar/rok dan tidak memicu *false positive* saat pemanasan. *(Retrain Needed via GitHub Actions / Colab T4).*
- [x] **`[AI-02]` Cross-Modal Gating & Kinematic Phase Lock (`IjrcSpeedSprintEngine` / `IjrcSprintDecoder`):**
  - Wajibkan konfirmasi fase vertikal *hip*/*ankle* terkalibrasi `[SIG-04]` (*minimum vertical lift* `>= 1.5 cm` + *refractory cooldown* `>= 100 ms` / batas fisik `600 SPM`) sebelum mengesahkan puncak probabilitas.
  - Mencegah *false positive* dari ayunan tangan/tali saat berdiri diam (*standing rope twirl*), tepuk tangan, atau suara tali menghantam kaki saat tersandung (*trip*).
- [x] **`[AI-03]` Kompensasi Frame Drop Kamera dengan `dt` Aktual & Resampling 33.3 ms:** Hitung seluruh turunan kecepatan & akselerasi di `KinematicSignalExtractor.kt` menggunakan selisih `timestampNs` aktual antar-frame. Jika `dt` aktual menyimpang `> 20%` dari `33.3 ms` (mis. turun ke 20 FPS saat HP panas), lakukan *linear resampling* ringan pada fitur 20-channel ke grid tetap `33.3 ms` sebelum masuk ke `JVX8`/`ONNX` agar *receptive field* MS-TCN/BiGRU tidak melar.
- [x] **`[AI-04]` Strict Hold-Out Test Set (Positif + Negatif):** Pisahkan **15–20 video baru** (outdoor, low-light, sudut & subjek baru, termasuk segmen diam/jalan/ambil HP/ayun tali tanpa lompat) sebagai *strict hold-out test set* yang tidak pernah disentuh Optuna/training, hanya dijalankan sekali sebelum rilis mayor. *(21 video di `manifest_holdout20.tsv` + `ground_truth_holdout20.csv`, diverifikasi oleh `training/vm_pipeline/eval_holdout.py` & `test_eval_holdout.py`).*
- [x] **`[AI-05]` Mixed-Backbone Training:** Ekstrak fitur ML Kit dari 115 video dan campurkan dengan fitur MediaPipe dalam satu dataset training (**GitHub Actions `.github/workflows/train-model.yml`** atau **Google Colab T4 GPU**) agar model invarian terhadap kedua backbone tanpa kode kompensasi berat di app. *(Retrain Needed).*
- [x] **`[AI-06]` Sub-Band Audio Split (60–250 Hz vs 2.5–8 kHz) & HPSS 9–11 Frame di Rust (`libjumpvex_core.so`):**
  - Implementasikan pemisahan pita energi benturan sepatu (`60–250 Hz`) vs desingan tali (`2.5–8 kHz`) dan *ring-buffer* HPSS `9–11 frame` di **`app/src/main/rust/`** (Zero-GC static buffers, tanpa `unwrap()` di JNI) dengan parity ketat terhadap `extract_poses.py`.
  - **False Positive Guard:** Wajibkan koinsidensi energi perkusif benturan sepatu dengan pita desingan tali agar suara musik bass atau teriakan sekitar tidak dihitung sebagai lompatan.
- [ ] **`[AI-08]` Session-Aware Release-Gate Calibration & Hard-Negative Mining:** Pisahkan video multi-sesi berdasarkan celah timestamp, confidence pose, dan aktivitas sebelum *peak detection*. Reset decoder pada setiap sesi, tambahkan *consensus gate* antara probabilitas model, hip/ankle bounce, distal confidence, dan audio rope-whip, lalu latih ulang dengan false peak dari *standing twirl*, *camera walk-up*, *rope untangling*, dan *mic release* sebagai *hard negatives*. Kalibrasi threshold hanya melalui *grouped cross-validation* pada data training/validation. Targetnya `0` false jump pada klip negatif dan `>= 94.0%` Strict Accuracy pada hold-out.
- [x] **`[AI-07]` Memori Jangka Pendek `LiveCausalJvx9Core` & Fitur Trik Eksplisit *(Digabung / Superseded ke `[AI-09]` v20)*:** Arsitektur causal GRU (`JVX9`) + ekspansi fitur trik kini dikerjakan satu paket di dalam `[AI-09]` agar tidak melakukan migrasi skema dua kali.
- [ ] **`[AI-09]` Engine v20 Reconstruction (Industrial-Grade Balanced Event-Peak Architecture & Multi-Scale TCN/GRU):** Rancang ulang model temporal v20 dengan *class-balanced sampling* (rasio positif vs *hard-negative* shuffle/dance), *multi-scale* TCN/GRU (`JVX9` causal Live + `ONNX` Studio) dengan *event-based peak/focal loss*, serta evaluasi ekspansi skema fitur (`20 -> 21+` channel hanya jika stabil di ML Kit & MediaPipe). Sinkronkan penuh `extract_poses.py` <-> `KinematicSignalExtractor.kt` <-> Rust `jumpvex_core`, perbarui golden vectors & parity tests, dan wajib lulus Strict Hold-Out Release Gate (`>= 94.0%` Strict, `0` neg FP, Redmi Note 9 `<= 0.80x`).
- [x] **`[AI-10]` Android AI Runtime Bridge Unification, Live `ch19` Y-Plane Wiring & `JVX9`/Calibration Parity:**
  - **Fix Studio 0-Jump & `pActive` Gate (`VideoJumpAnalyzer.kt`):** Kembalikan `emptyList()` (bukan `null`) saat ONNX memprediksi `0` lompatan di video negatif agar hasil negatif tidak jatuh kembali ke hitungan kasar Pass-1; aktifkan gating `pJump * (0.35 + 0.65 * pActive)` via `StandardSkipDecoder` dan ganti `minDistFrames = 5` dengan refractory berbasis waktu `>= 100 ms` (aman untuk 60 FPS).
  - **Wire Live `ch19` Y-Plane Optical Rope (`PoseAnalyzer.kt` -> `JumpRopeViewModel.kt`):** Baca ROI tumit `80x24` langsung dari `ImageProxy.planes[0]` (Y-plane luma, Zero-Copy `< 0.3 ms/frame`) ke `OpticalRopeTracker` -> `updateLiveOpticalRopeEnergy(...)` agar kanal `ch18`/`ch19` Live aktif.
  - **Aktifkan `LiveCausalJvx9Core` & `AiEngineSession`:** Ganti loader *hardcode* `LiveCausalJvx8Core` dengan `JVX9 -> fallback JVX8`, hilangkan alokasi `FeatureFrame` per-frame & skala palsu `1f` di Live (`JumpRopeViewModel.kt:672`), satukan Live & Studio melalui `AiEngineSession`, dan bersihkan aset lawas `v7`.
  - **Paritas Audio `ch16`/`ch17` & `model_meta.json` Dinamis:** Jalankan HPSS `isolateSubBandCoincidentSeries` sebelum inferensi ONNX di Studio, samakan `ch16`/`ch17` ke *windowed max* `+-15 ms` + *online MAD Z-score* (setara `extract_poses.py`), serta baca threshold kalibrasi otomatis dari `model_meta.json` hasil `calibrate_ai08.py`.
  - **Live Neural Veto & Zero-GC Audio Bridge (`FusionEngine.kt`, `StftAudioEngine.kt`, `JumpRopeViewModel.kt`):** Izinkan `neuralActiveProb` / `neuralVarProb` menolak false positive sejak lompatan ke-0 (bukan hanya outro `>= 12` lompatan), hapus `stftAudioEngine.snapshotHistory().toList()` 30x/detik di Live dengan mengekspos `peakWhipInWindow33ms` + `latestAudioMadZ` Zero-GC langsung dari `StftAudioEngine`, dan tambahkan `-keep class com.jumpropeai.ai.temporal.** { *; }` di `app/proguard-rules.pro` untuk keamanan R8 release.
  - **Nuclear Train-Serve Parity Fixes (#11-#13 — `OpticalRopeTracker.kt`, `VideoJumpAnalyzer.kt`, `KinematicSignalExtractor.kt`):** Bagi `opticalSubFootRopeEnergy` dengan `10.0f` sebelum masuk `ch19` agar persis setara `extract_poses.py:505` (mencegah clipping datar `6.0`); hitung dan isi `ch18` (`opticalKneeAnkleEnergy` = `abs(ankY - prevAnkY) / (legScale * 0.12)`) di `KinematicSignalExtractor` agar tidak mati `0.0`; serta ganti lookup audio `currentMs / 10L` & `timestampMs / 5L` di `VideoJumpAnalyzer.kt:471,1307` dengan binary search pada `timestampMs` aktual agar nol drift (`0 ms` vs `408 ms` pada audio 44.1 kHz 3 menit).
  - **Studio 30 FPS Resampling & Sidecar Cache Integrity (#14-#15 — `VideoJumpAnalyzer.kt`, `SidecarTelemetryCache.kt`):** Resample fitur `collectedFeatures` ke grid tetap `33.3 ms` (30 FPS) sebelum masuk `StudioOnnxTemporalCore` agar video 60 FPS / 24 FPS / VFR tidak melar/menyusut di kernel temporal & `wrist_orbit_2d`; aktifkan pembacaan `readSidecarMapped` di Studio dan naikkan `SidecarTelemetryCache.SCHEMA_VERSION` dari `1 -> 2` agar cache lama ber-`ch18=0`/`ch19=6` otomatis hangus.
  - **IJRC Neural Decoder & Live Trick Scale Parity (#16-#17 — `VideoJumpAnalyzer.kt`, `JumpRopeViewModel.kt`, `TrickClassifier.kt`):** Sambungkan mode `IJRC Speed` ke `IjrcSprintDecoder` berbasis output neural `pLeftStep`/`pRightStep` (tidak lagi membuang hasil ONNX di `VideoJumpAnalyzer.kt:1331`), serta teruskan `torsoScalePx`/`legScalePx` asli dari `KinematicSignalExtractor` ke `TrickClassifier` agar deteksi `SKIERS` (5x over-sensitive) dan `TOAD` (margin 120x menyusut) akurat di Live.

---

## 2. Quick Wins Sinyal, Sinkronisasi & Infrastruktur (`[SIG-*]`)

- [x] **`[SIG-01]` Adaptive One-Euro Filter (`OneEuroFilter` in Rust + JNI + PyO3):**
  - Wire `JumpvexNativeBridge.filterSeriesDirect` ke `KinematicSignalExtractor.kt` untuk `LEFT_ANKLE`, `RIGHT_ANKLE`, `LEFT_HEEL`, dan `RIGHT_HEEL` menggunakan pre-allocated `DirectByteBuffer` pools (Zero-GC; guard anti-denormal `< 1e-12f` & `dt <= 0`) untuk menstabilkan **GCT ms** dan meredam *jitter* pose tanpa menambah latensi *(bergantung pada `[AI-03]`)*.
  - **Mandatory Parity Gate:** Mirror parameter `OneEuroFilter` (`min_cutoff`, `beta`, `d_cutoff`) melalui `jumpvex_core.py_one_euro_filter_series` di `training/vm_pipeline/extract_poses.py` dan verifikasi via `python3 .agent/scripts/verify_schema_parity.py`.
- [x] **`[SIG-02]` Sinkronisasi Jam Tunggal & Hardware Audio Timestamp:** Samakan seluruh timestamp `CameraX` dan `AudioRecord` di `MonotonicClockSync.kt` menggunakan `SystemClock.elapsedRealtimeNanos()` + `AudioRecord.getTimestamp()` + `ImageProxy.imageInfo.timestamp` agar nol *clock drift* & memangkas jitter 15–40 ms.
- [x] **`[SIG-03]` High-Pass Wind Filter 80 Hz + Adaptive Noise Floor:** Tambahkan filter *high-pass* 80 Hz di Rust (`libjumpvex_core.so`) dan *noise floor gate* adaptif (2 detik diam) agar embusan angin *outdoor* tidak memicu puncak perkusif palsu.
- [x] **`[SIG-04]` Kalibrasi Skala Fisik Head-to-Ankle, Camera Pitch & Framing Distance Warning:**
  - Baca `TYPE_GRAVITY` saat sesi Live dimulai di `PhysicalScaleCalibrator.kt` untuk kompensasi proyeksi vertikal `1 / cos(theta)` (clamped `<= 45 deg`).
  - Kunci faktor `mmPerPixel` dari rasio *head-to-ankle* 1 detik berdiri tegak, dan tampilkan peringatan pra-latihan *"Move closer (2-3m) for best rope tracking"* jika tinggi *bounding box* tubuh `< 35%` tinggi layar.
- [x] **`[SIG-05]` Kompensasi Bluetooth Audio Latency untuk Pacemaker:** Tambahkan opsi kalibrasi *Bluetooth Offset* (default `-150 ms` untuk TWS/earbuds) pada `PacemakerSynthesizer.kt` (`100–420 SPM`, hingga `500 SPM` IJRC) agar ketukan suara tetap sinkron dengan ketukan visual.
- [x] **`[SIG-06]` Bilateral Asymmetry Index Kiri-Kanan:** Hitung selisih tinggi puncak *ankle* dan amplitudo *wrist* kiri vs kanan sebagai metrik kualitas teknik & pencegahan cedera pasca-latihan.
- [x] **`[SIG-07]` Reusable `OrtSession`, Sidecar Telemetry Cache & SoC GPU Blacklist:** Format *sidecar*: biner datar `.jvxsidecar` bernama sama dengan video (header: versi skema, `dt` aktual, 20 channel), dibaca via `MappedByteBuffer`.
  - Pertahankan `OrtSession` selama layar Video Studio terbuka dan simpan *sidecar* pose/fitur saat rekam Live agar tidak mengekstrak ulang dari nol di Studio.
  - Arahkan GPU lawas (Mali/Adreno lama) langsung ke XNNPACK CPU tanpa jeda kompilasi shader.
- [x] **`[SIG-08]` Active Learning Anonim ("Tandai Kesalahan Hitungan / False Positive"):** Tambahkan tombol ekspor *keypoint tensor* anonim (tanpa video wajah) + label koreksi (*Missed Jump* vs *False Positive*) di Video Studio untuk mengumpulkan *edge-case* training v19 secara aman privasi. Ekspor sebagai file `.jvxfix` (`+-1.5 detik`, 20-channel, `~3 KB`, tanpa video) via Android Share Sheet (GitHub Issue), hanya setelah persetujuan pengguna.
- [ ] **`[SIG-09]` Android Sensor Layer Hardening (Camera2, AudioRecord, Pocket IMU, Gravity & Optical Reset):**
  - **Fix `Camera2Policy.choose` `lowLight` Parameter & Normal-Mode 30 FPS (`CameraPreview.kt`, `Camera2Policy.kt`):** Hapus bug duplikasi `isIjruSprint, isIjruSprint` yang menggelapkan kamera `-2.0 EV` saat IJRU Sprint dan mengunci 60 FPS di mode normal Helio G85; kunci 60 FPS hanya saat `sprint == true` dan gunakan `PreviewView.ImplementationMode.PERFORMANCE`.
  - **Android 12+ Safe IMU Rate & Background Thread (`PocketImuEngine.kt`):** Ganti `SENSOR_DELAY_FASTEST` (berisiko `SecurityException` tanpa `HIGH_SAMPLING_RATE_SENSORS`) dengan `10_000 us` (`100 Hz`, bebas izin tambahan) + `HandlerThread` terpisah agar tidak membebani Main UI Thread.
  - **Audio JNI Thread-Safety, `UNPROCESSED` Source & Audio Priority (`StftAudioEngine.kt`):** Lindungi `windHpfStateBuf` & `subBandStateBuf` dari data race antara `reset()` dan `recordThread`, pilih `AudioSource.UNPROCESSED` (API 24+, fallback `CAMCORDER`/`VOICE_RECOGNITION`) agar cambukan tali tidak diredam NS/AGC MIUI, dan naikkan prioritas thread ke `Process.THREAD_PRIORITY_AUDIO`.
  - **Live Gravity Pitch Calibration & Camera-Flip Optical Reset (`JumpRopeViewModel.kt`, `PoseAnalyzer.kt`):** Sambungkan `Sensor.TYPE_GRAVITY` + `observeStandingFrame` ke `PhysicalScaleCalibrator` di sesi Live, dan panggil `opticalRopeTracker.reset()` otomatis setiap kali kamera berganti Depan <-> Belakang.
  - **Echo-Mute Noise-Floor & Unmute-Spike Guard (`StftAudioEngine.kt`):** Saat `muted == true` (`notifySpeakerOutput`), lewati pembaruan *noise floor* 2 detik dan reset `hasPrevSpectrum = false` di tepi *unmute* agar tidak meracuni *noise floor* ke `0` atau memicu puncak fluks palsu.
  - **rPPG Camera Exclusivity & Per-Plane YUV Strides (`JumpRopeScreen.kt`, `ProV6Dialogs.kt`):** Unbind `CameraPreview` sementara dialog rPPG aktif (mencegah crash/gagal bind kamera ganda pada Helio G85 saat kamera depan aktif) dan baca `rowStride`/`pixelStride` plane Y, U, V secara terpisah.
  - **Music-Resilient `IdleFrameGate` (`IdleFrameGate.kt`):** Lindungi `IdleFrameGate` agar musik latar/suara bicara tidak mematikan *skip frame diam* di Video Studio.
  - **No-Teardown Live Audio Callback Swap (`StftAudioEngine.kt`, `JumpRopeViewModel.kt`):** Saat `AudioRecord` sudah aktif, perbarui callback `onAudioOnlyJump`/`onDoubleClap` via `@Volatile` tanpa `stopLiveCapture()` -> `startLiveCapture()` beruntun agar hardware mic MIUI tidak gagal inisialisasi (`STATE_UNINITIALIZED`).
  - **Offline Audio Start-PTS Alignment & Pacemaker Echo-Mute Window (`VideoJumpAnalyzer.kt`, `PacemakerSynthesizer.kt`):** Terapkan `firstAudioPtsMs` dari `bufferInfo.presentationTimeUs` sebagai `startOffsetMs` pada `StreamingOfflineSession` (video WA/IG/potongan), dan perpanjang/selaraskan *echo-mute* Pacemaker agar tidak kedaluwarsa sebelum bunyi keluar dari speaker.

---

## 3. Quick Wins Kamera, Rust Optical Rope & Presisi Sub-Frame (`[CAM-*]`)

- [x] **`[CAM-01]` Dynamic ROI Berbasis Keypoint Tumit + Temporal Differencing & 50/60 Hz AC Flicker Suppression di Rust (`libjumpvex_core.so`):**
  - Geser kotak pindai tali mengikuti koordinat `heel`/`foot_index` (2–5 cm di bawah sol sepatu) di setiap frame.
  - Eksekusi `Frame[t] - Frame[t-1]` langsung di **Rust (`app/src/main/rust/`)** via `DirectByteBuffer` hanya pada **Y-plane (luma) NV21** di ROI tumit (`<= 120x60 = 7.200 byte`, tanpa konversi RGB, buffer pre-allocated / zero-GC) + *static background mask* 1 detik awal untuk menutupi nat keramik lantai.
  - **False Positive Guard:** Terapkan *temporal band-stop* (menolak kedipan lampu AC 50/60 Hz indoor & bayangan lambat) serta wajibkan korelasi fase dengan puncak vertikal tumit.
- [x] **`[CAM-02]` Deteksi Trip, 3D Wrist-Z & Tolak False Positive Berbasis Jerk Analysis:**
  - Tambahkan fitur turunan ketiga pergelangan kaki (*ankle jerk*) & asimetri pendaratan ekstrem untuk menolak *trip* dan langkah jalan biasa secara instan tanpa menunggu jeda 1–2 detik *(bergantung pada `[AI-03]` & `[SIG-01]`)*.
  - *(v20 Schema Candidate — Retrain Needed)* Evaluasi penambahan `wrist_z_offset` (`worldLandmarks`) untuk memisahkan **EB Swing (behind-the-back)**, **Side Swing**, dan **Criss Cross** tanpa mengubah tensor aktif 20-channel v18 sebelum retrain penuh.
- [x] **`[CAM-03]` (v20) Camera2Interop (60 FPS IJRU Sprint & Shutter Maksimal 1/100s):**
  - Di mode IJRU 30s Sprint, minta `CONTROL_AE_TARGET_FPS_RANGE = Range(60, 60)` (`480x360`) agar lompatan `> 300 SPM` tertangkap 10–12 frame.
  - Di kondisi *low-light*, batasi `SENSOR_EXPOSURE_TIME <= 10_000_000L` (`10 ms` / `1/100s`) atau `-2 EV` setelah mengecek `INFO_SUPPORTED_HARDWARE_LEVEL`, dengan fallback aman ke Auto-AE untuk perangkat *Camera2 LEGACY*.
- [x] **`[CAM-04]` Luma & Edge-Contrast Gate + Dataset "Skenario Neraka":** Tandai kanal `OpticalRopeTracker` sebagai *uncertain* saat kontras tepi ROI kaki terlalu rendah *(Luma/Contrast Gate complete; 5–10 video skenario ekstrem `> 300 SPM`, `50–150 lux`, tali PVC + matras + musik bass keras ditrack di `[AI-04]`)* .
- [x] **`[CAM-05]` Sub-Frame Parabolic Peak Interpolation (`interpolate_peak_ms`):**
  - Haluskan timestamp puncak probabilitas 30/60 FPS di `ModeDecoder.kt` (`StandardSkipDecoder`, `IjrcSprintDecoder`) dan `VideoJumpAnalyzer.kt` menggunakan `JumpvexNativeBridge.interpolatePeakMs`.
  - Hitung **Rope-to-Landing Latency (`t_land - t_rope` dalam `ms`)** dengan memasangkan puncak sub-frame 200 Hz HPSS rope-pass terhadap lembah pendaratan sub-frame pergelangan kaki.

---

## 4. Quick Wins UI/UX Aplikasi Android (`[UI-*]`, Bahasa Inggris Internasional)

- [x] **`[UI-01]` 3D Rope Phase Arc, Athlete Telemetry HUD & Label Bahasa Atlet:**
  - Render busur tali catenary 3D kontinu (`Front / Side / Top`) di `SkeletonStyleRenderer.kt` yang digerakkan oleh `RopePhaseKalmanSolver` (`theta`, `omega`).
  - Tampilkan indikator **Athlete HUD** bersih (`ON PACE FOR ...`, `RHYTHM %`, dan `Rope-to-Landing ms`) di `JumpRopeScreen.kt` dan `StudioTelemetryGraphs.kt`, sambil membatasi osiloskop probabilitas neural mentah di dalam tab Telemetry Lab.
  - Ganti label Video Studio: `Fast 30fps` -> `Quick Scan (Battery Saver)` dan `Heavy VAR` -> `Pro Precision (Ref Mode)`; pindahkan ekspor `.ZIP Logs` mentah ke menu titik tiga (`⋮`) *Developer / Export Data*.
- [x] **`[UI-02]` Glanceability Jarak 2–3 Meter, Audio Form Coaching & Thermal Secondary Render Throttling:**
  - Perbesar angka lompatan utama dengan kontras AMOLED (`#0D1321` / `#000000` + IceMint `#2EE59D`) dan sambungkan asimetri *wrist/ankle* (`[SIG-06]`) ke TTS ringan (*cooldown* 15–20 detik) + indikator kontras tali pra-latihan.
  - Perluas `ThermalGovernor.kt` agar saat Android melaporkan `THERMAL_STATUS_MODERATE` (`> 39°C` di Helio G85), *redraw* kanvas sekunder di-throttle ke `10–15 Hz` sementara grid inferensi AI tetap terkunci pada `33.3 ms` (tanpa dynamic AI frame-skipping).
- [x] **`[UI-03]` Umpan Balik Tracking Lost:** Tambahkan bingkai tepi layar oranye lembut + peringatan suara singkat (*"Feet out of frame, step back"*) saat tubuh/kaki keluar dari kamera.
- [x] **`[UI-04]` Keamanan & Panduan Sinyal rPPG:** Tampilkan indikator stabilitas sinyal real-time (merah -> hijau saat tekanan jari pas) dan matikan *torch/flash* otomatis tepat setelah 15 detik.
- [x] **`[UI-05]` WakeLock & Orientation Lock Saat Countdown 3-2-1:** Aktifkan `FLAG_KEEP_SCREEN_ON` + kunci orientasi otomatis (`ActivityInfo.SCREEN_ORIENTATION_LOCKED`) saat *countdown* 3-2-1 dimulai agar MIUI/HyperOS tidak meredupkan layar dan rotasi tak sengaja tidak memutus CameraX.
- [x] **`[UI-06]` Core-First UX & Peripheral Feature Freeze (Progressive Disclosure):** Bekukan penambahan fitur periferal baru selama siklus v19 dan pindahkan fitur sekunder (rPPG, 2P Battle, Pocket IMU) ke menu *Labs / Advanced* agar *Day-1 UX* pengguna baru fokus penuh pada 2 *core loop* utama (*1-Tap Live Workout* & *Video VAR Studio*) *(bergantung pada `[UI-01]`)*.
- [x] **`[UI-07]` Skeleton 2D Core-Chain, Anti-Swap & Hologram Bot:** Fokus render ke 12–14 titik rantai kinetik inti (hapus wajah/jari, zero-GC pre-allocated `FloatArray`), kunci mirroring (`1f - x` hanya Live kamera depan) + offset `ContentScale.Fit`, tambahkan *Kinematic Continuity Guard* (anti limb-swap), color-coding Kiri (`#2EE59D`) vs Kanan (`#38BDF8`) + alert asimetri/trip, serta opasitas 50% pada avatar 3D (*Hologram Bot*) *(bergantung pada `[SIG-01]`, `[SIG-06]`, `[CAM-02]`)*.
- [x] **`[UI-08]` Video Studio Ergonomics & Frame-Step VAR:** Sembunyikan baris skin avatar secara default (muncul saat `Bot` aktif), auto-hide sub-tab saat playback, tambah tombol `[-1 Frame]`/`[+1 Frame]` + *haptic tick* & marker trip/trik di timeline, urutkan 4 sub-tab prioritas atlet, dan hilangkan duplikasi persen analisis (`"Analyzing Video..."`) *(bergantung pada `[UI-01]`)*.
- [x] **`[UI-09]` Export Modal Separation, HUD Presets & Safe-Zone Watermark (Media3):** Ganti `"Transparent Sticker"` -> `"PNG Sticker"` (`maxLines = 1, softWrap = false`), pisahkan konten tab `[Photo]` vs `[Video]`, sediakan 3 preset posisi HUD (*Top-Stack*, *Bottom-Card*, *Minimal Corner*) + preview 1 frame, opsi `720p Fast Share` vs `1080p HQ` + ETA, serta watermark *Intro & Milestone Only* dengan Safe-Zone Padding (`>= 48dp` atas, `>= 16dp` kiri pada 9:16).
- [x] **`[UI-10]` Jumpvex Signature Telemetry Export & Single-Identity Watermark Overhaul (Non-F1, Rival Benchmark `@NEXTJUMPAI`):**
  - **Konsolidasi 5 -> 1 Watermark Tunggal:** Hapus seluruh 5 template watermark lama di `WorkoutCardRenderer.kt` (`MINIMAL_STRAVA`, `NIKE_EDITORIAL`, `NEON_PULSE`, `ACTIVITY_RING`, `CORNER_STAMP`) dan ganti menjadi **1 identitas tunggal khas Jumpvex (`JUMPVEX_SIGNATURE`)** berbasis palet **Deep Midnight (`#0D1321` / `#151D2E`) + Ice Mint (`#2EE59D`)** dengan tipografi bersih & badge logo Jumpvex tajam (tanpa gaya F1 HUD merah/kuning).
  - **Broadcast-Grade Telemetry Overlay (Media3 Export & Studio):** Tambahkan *5-Second Split Blocks* (intensitas Ice Mint), *Live Speed Sparkline*, *Rhythm %*, *On-Pace Projection* (`ON PACE FOR ...` + delta vs start pace), *Rope-to-Landing ms* (memanfaatkan `[CAM-05]`), serta *Final Score Summary Card* pada 2–3 detik akhir video ekspor.
  - **Hardware & Zero-GC Guardrail:** Seluruh `Paint`/`Path`/`RectF` di-pre-allocate (Zero-GC), dijalankan khusus pada *Media3 Export / Video Studio* (nol tambahan beban pada Live CameraX `33.3 ms` grid Helio G85), dan menjaga Safe-Zone Padding (`>= 48dp` atas, `>= 16dp` kiri) pada semua rasio aspek (`9:16`, `16:9`, `1:1`). *(Bergantung pada `[UI-09]` & `[CAM-05]`; dieksekusi setelah `[AI-08]`/`[AI-09]` stabil).*

---

## 5. Quick Wins Repositori GitHub (`[REPO-*]`)

- [x] **`[REPO-01]` Piramida Terbalik `README.md` & Maksimal 4 Badge:** 3 kalimat bahasa manusia + tombol **Download Latest APK** besar + GIF demo singkat (5–8 detik) + maksimal 4 badge bersih di atas; pindahkan detail arsitektur AI & Rust ke `docs/ARCHITECTURE.md`.
- [x] **`[REPO-02]` Interactive Web Demo Tanpa Install APK:** Tambahkan tombol **"Try Live Sample Session in Browser"** di bagian atas `README.md` yang langsung membuka Web Telemetry Lab (GitHub Pages) dengan 1 contoh sesi IJRU 30s Sprint + grafik osiloskop VAR.
- [x] **`[REPO-03]` Distribusi Resmi GitHub Releases & Release Notes 2-Bagian:** Pertahankan distribusi resmi Android melalui **GitHub Releases** (`arm64-v8a`, bertanda tangan `jumpvex-oss.jks` + `SHA256SUMS.txt` + auto-update via `AppUpdateChecker.kt`) dan pisahkan Release Notes menjadi **What's New (For Athletes)** dan **Technical Changelog**, dengan nol referensi ke distributor APK pihak ketiga.
- [x] **`[REPO-04]` Rapikan Direktori Root Repo:** Pindahkan `ground_truth_all_videos.csv` dan `ground_truth_all_videos.json` dari root ke `training/dataset/` (serta sinkronkan path di script training dan `RealVideosBenchmarkTest.kt`).

---

## 6. Sudah Selesai & Daftar Lengkap Kritik yang Dikecualikan (Beserta Alasan Teknis)

### A. Sudah Selesai di `v8.3.2`
- **Peak Clipping oleh `PoseStrideInterpolator`:** Dimatikan di Heavy VAR (paksa full 30 FPS MediaPipe Full GPU, nol interpolasi 15 FPS).
- **Kegagalan `IdleFrameGate` Memotong Frame Akhir:** Dimatikan di Heavy VAR agar ~2.25 detik (~68 frame) tidak lagi terbuang.
- **Soft Gaussian Peak Targets & Penghitung Utama ONNX:** `train_v18.py` sudah memakai *Soft Gaussian* (`0.45 / 1.0 / 0.45`) dan `studio_temporal_v18.onnx` (`98.51% Strict / 100.0% Vol`) sudah menjadi penghitung utama Heavy VAR.

### B. Dikecualikan / Ditolak (Beserta Alasan Teknis)
1. **Kuantisasi ONNX ke INT8 / FP16 & NNAPI/QNN Provider:** Model `studio_temporal_v18.onnx` hanya **178 KB** (~1–2% beban CPU; ~95% beban ada di MediaPipe Pose). Kuantisasi INT8 berisiko menurunkan *Strict Accuracy* `98.51%` demi penghematan waktu yang nyaris nol.
2. **Dynamic FPS / Frame-Skipping Adaptif saat Fase Melayang (Apex) pada `>39°C`:** Mengubah FPS naik-turun di tengah siklus lompatan merusak kontinuitas *receptive field* model temporal (`JVX8`/`ONNX`) dan berisiko mengulang *peak clipping*.
3. **Dual-Microphone (`AudioSource.UNPROCESSED`) untuk Spatial Noise Cancellation:** Fragmentasi HAL Android sangat parah — mayoritas HP kelas menengah tidak mengekspos 2 kanal mikrofon independen ke aplikasi pihak ketiga.
4. **Multi-Task Sub-Frame Boundary Offset Regression Head:** Memaksa ganti format biner `JVX8 -> JVX9` & *re-tuning* loss; digantikan oleh **Parabolic Peak Interpolation** (`[CAM-05]`, nol perubahan model).
5. **Dynamic RoI Cropping Manual pada Buffer `CameraX NV21`:** MediaPipe & ML Kit *stream mode* sudah memiliki internal RoI tracker; cropping manual berisiko memotong tangan/tali saat *wide swing*.
6. **Akselerometer Lantai (Getaran Mikro Hentakan Kaki):** Getaran lantai sangat tidak konsisten antar permukaan (keramik vs matras vs kayu) dan rentan memicu *false positive* saat HP bergoyang.
7. **Auto-DND Sistem Penuh (`ACCESS_NOTIFICATION_POLICY`):** Butuh izin sistem invasif; digantikan oleh **WakeLock + Orientation Lock (`[UI-05]`)** + *Audio Focus Guard*.
8. **Retroactive ONNX Look-Ahead 300 ms di Mode Live:** Menambah beban CPU/panas jika ONNX berjalan kontinu bersama ML Kit + CameraX; lebih bersih mengoptimalkan `JVX8` untuk Live dan ONNX penuh di Video Studio.
9. **Harmonic Phase-Locked Loop (PLL) Visual Tali & Class-Balanced Temporal MixUp 19 Trik:** Ditunda ke fase riset pasca-v19 karena butuh anotasi sudut tali 3D dan dataset trik langka yang memadai.
10. **Automated ONNX F1-Score CI Gate per PR & Kontribusi Non-Coder (`CONTRIBUTING.md`):** Ditunda ke fase komunitas setelah `[AI-04]` dan `[REPO-01]` selesai dibangun.
11. **Audio STFT 400 Hz sebagai Pengganti 60 FPS:** Melanggar konstanta STFT 200 Hz (hop 5 ms) & hot-path zero-GC, serta menambah beban CPU/panas di Helio G85.
12. **Dense Optical Flow (RAFT) atau Full 3D Human Mesh (HMR 2.0 / WHAM) in Live Mode:** Melebihi bandwidth memori Mali-G52 MC2 (`< 5 FPS` dan memicu *thermal throttling* berat di Helio G85).
13. **Distribusi APK Pihak Ketiga (Third-Party Stores):** Ditolak/dihapus; rilis publik resmi Android difokuskan 100% melalui **GitHub Releases** (`arm64-v8a`, bertanda tangan `jumpvex-oss.jks` + `SHA256SUMS.txt`).

---

## 7. Long-Term Architectural Roadmap (Post-v19 / v20+ Strategic Pillars)
1. **Single-Source Rust DSP via `PyO3` / `maturin`:** Menghilangkan drift fitur Kotlin <-> Rust <-> Python dengan mengompilasi `app/src/main/rust/` menjadi Android `libjumpvex_core.so` sekaligus wheel Python `jumpvex_core` untuk `extract_poses.py`.
2. **Modular SDK Separation (`jumpvex-core`):** Memisahkan kinematika inti lompat tali, fisika tali, dan audio HPSS dari ekstensi sekunder (`ShuffleClassifier`, `rPPG` torch/flash heart rate, `2P Battle`) untuk mencegah kebocoran termal dan membuka target lintas platform (iOS `.xcframework` / WebAssembly).
3. **Compact Sequence Model Evolution (`Tiny Mamba / S4 < 300 KB`):** Seiring bertambahnya korpus latihan dari auto-labeling VAR Studio, evaluasi State Space Models kompleksitas linear `O(N)` (`< 300 KB`, `< 2%` CPU) untuk kombo freestyle kompleks (`EB -> Criss Cross -> Mic Release`).
4. **Decoupled `PoseBackbone` untuk Google LiteRT / NPU Delegates:** Mengabstraksikan MediaPipe Pose di balik antarmuka `PoseBackbone` agar model single-person **Google LiteRT / RTMPose-Tiny** dapat memindahkan beban pose `95%` ke delegasi GPU/NPU mobile.
5. **16 KB ELF Page Alignment & Dual-Licensing Readiness:** Menjaga `-Wl,-z,max-page-size=16384` untuk kompatibilitas Android 15/16+ serta menjaga batas modul tetap bersih untuk kesiapan *dual-licensing* (komunitas GPL-3.0 + SDK mitra perangkat keras komersial).

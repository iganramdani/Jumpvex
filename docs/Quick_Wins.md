# Quick Wins Engine v19 — Jumpvex AI, UI/UX & Repo Roadmap

Dokumen prioritas peningkatan **Jumpvex AI Engine v19**, **UI/UX Android**, dan **Repositori GitHub** berdasarkan audit teknis menyeluruh dan hasil pengujian nyata di perangkat (`v8.3.2`).

---

## Release Gate Metrics (Kriteria Lulus Rilis v19)

Sebelum Engine v19 dinyatakan siap rilis ke publik, seluruh kriteria berikut wajib terpenuhi:
- **Strict Accuracy (Strict Hold-Out Set 15–20 Video Baru `[AI-04]`):** Minimal **`>= 94.0%`** pada video yang belum pernah disentuh training/Optuna.
- **Volume & Strict Accuracy (115-Video Benchmark):** Studio terjaga di **`>= 99.5% Vol` / `>= 98.5% Strict`**; Live terjaga di **`>= 99.5% Vol` / `>= 94.0% Strict`** (nol regresi akibat `[AI-01]` Keypoint Dropout atau `[AI-06]` Audio Split).
- **Latensi & Termal (Redmi Note 9 / Helio G85):** `RealtimeFactor <= 0.80x` pada mode Live, tanpa *thermal crash* selama sesi **IJRU 3-Minute Endurance**.
- **Thermal FPS Telemetry (Redmi Note 9):** Selama 3 menit penuh, penurunan FPS akibat *thermal throttling* `<= 15%` dan FPS minimal `>= 25`.
- **Train-Serve Parity:** Resampling, One-Euro, dan fitur baru identik antara Kotlin dan `training/vm_pipeline/extract_poses.py`.
- **Zero Crash / Fallback Aman:** Uji khusus pada perangkat **Camera2 `LEGACY`** agar batas shutter speed 1/100s (`[CAM-03]`) fallback mulus ke Auto-AE tanpa *crash* kamera.

---

## Urutan Eksekusi Berdasarkan Dependensi (Fase 1 → Fase 3)

- **Fase 1 — Pondasi Waktu, Data & Stabilitas:** `[AI-04]` Strict Hold-Out Set → `[SIG-02]` Sinkronisasi Jam Tunggal (`elapsedRealtimeNanos` + `AudioRecord.getTimestamp()`) → `[AI-03]` Kompensasi `dt` Aktual → `[SIG-04]` Kalibrasi Skala Fisik & Framing Distance.
- **Fase 2 — Ekstraksi Fitur & Model v19:** `[SIG-01]` One-Euro Filter → `[CAM-02]` Jerk Analysis (Trip) → `[AI-02]` Cross-Modal Gating → `[AI-06]` Sub-Band Audio Split + HPSS 9–11 Frame → `[AI-01]` Keypoint Dropout Augmentation → retrain & evaluasi di VPS.
- **Fase 3 — Presisi Sub-Frame, Camera2Interop, UI & Repo:** `[CAM-05]` Parabolic Peak Interpolation → `[CAM-03]` Camera2Interop (60 FPS IJRU + Shutter 1/100s) → `[UI-01..09]` Pembenahan UI/UX, Skeleton/Studio/Export HUD, WakeLock & Core-First UX → `[REPO-01..04]` Piramida Terbalik README, Web Demo & Distribusi F-Droid/IzzyOnDroid.

- **v19.0 Core (Akurasi & Sinyal):** `[AI-04]` → `[AI-01]` → `[AI-02]` → `[AI-06]` → `[SIG-01]` → `[CAM-02]` → `[CAM-01]` → `[CAM-05]` → `[AI-05]` → retrain → Release Gate.
- **v19.1 UX & Distribusi:** `[UI-01..09]`, `[REPO-01..04]`, `[SIG-07]`, `[SIG-08]`.
- **v19.2 Opsional (hanya jika v19.0 lulus Release Gate):** `[CAM-03]` Camera2Interop, `[AI-07]` GRU (butuh JVX9).

---

## 1. Quick Wins AI & Training (`[AI-*]`)

- **`[AI-01]` Keypoint Dropout Augmentation (VPS Trainer):** Tambahkan *random ankle/foot keypoint dropout* pada `apply_biomechanical_augment()` di [`train_v18.py`](../training/vm_pipeline/train_v18.py) agar model tetap akurat saat kaki tertutup celana longgar/rok.
- **`[AI-02]` Cross-Modal Gating Saat Trip (`IjrcSpeedSprintEngine`):** Wajibkan konfirmasi fase vertikal *hip*/*ankle* (*kinematic phase lock*) agar suara tali saat tersandung (*trip*) tidak dihitung sebagai lompatan sah.
- [x] **`[AI-03]` Kompensasi Frame Drop Kamera dengan `dt` Aktual & Resampling 33.3 ms:** Hitung seluruh turunan kecepatan & akselerasi di `KinematicSignalExtractor` menggunakan selisih `timestampNs` aktual antar-frame. Jika `dt` aktual menyimpang `> 20%` dari `33.3 ms` (mis. turun ke 20 FPS saat HP panas), lakukan *linear resampling* ringan pada fitur 20-channel ke grid tetap `33.3 ms` sebelum masuk ke `JVX8`/`ONNX` agar *receptive field* MS-TCN/BiGRU tidak melar.
- **`[AI-04]` Strict Hold-Out Test Set:** Pisahkan **15–20 video baru** (outdoor, low-light, sudut & subjek baru) sebagai *strict hold-out test set* yang tidak pernah disentuh Optuna/training, hanya dijalankan sekali sebelum rilis mayor.
- **`[AI-05]` Mixed-Backbone Training:** Ekstrak fitur ML Kit dari 115 video dan campurkan dengan fitur MediaPipe dalam satu dataset training (Colab T4 / GitHub Actions) agar model invarian terhadap kedua backbone tanpa kode kompensasi di app. *Retrain Needed.*
- **`[AI-06]` Sub-Band Audio Split (60–250 Hz vs 2.5–8 kHz) & HPSS 9–11 Frame:** Pisahkan benturan sepatu (rendah) dari desingan tali PVC/speed rope (tinggi) untuk akurasi Double Under di atas matras karet, sekaligus pangkas latensi HPSS ~40%.
- **`[AI-07]` Memori Jangka Pendek `LiveCausalJvx9Core` & Fitur Trik Eksplisit (v19.2):** Tambahkan 1 layer *lightweight causal GRU* dengan memori **2–3 detik** + *auto-reset* hidden state saat diam `> 1.0 detik` (mis. setelah trip), plus fitur *Mid-Torso Cross Distance* & sudut lengan bawah untuk membedakan *Side Swing* vs *Criss-Cross*.

---

## 2. Quick Wins Sinyal, Sinkronisasi & Infrastruktur (`[SIG-*]`)

- **`[SIG-01]` One-Euro Filter pada Keypoint Kaki:** Terapkan *Adaptive Low-Pass Filter* (halus saat diam, responsif saat lompat cepat) pada koordinat *ankle/heel* untuk menstabilkan **GCT ms** tanpa menambah latensi *(bergantung pada `[AI-03]`)*.
- [x] **`[SIG-02]` Sinkronisasi Jam Tunggal & Hardware Audio Timestamp:** Samakan seluruh timestamp `CameraX` dan `AudioRecord` menggunakan `SystemClock.elapsedRealtimeNanos()` + `AudioRecord.getTimestamp()` + `ImageProxy.imageInfo.timestamp` agar nol *clock drift* & memangkas jitter 15–40 ms.
- **`[SIG-03]` High-Pass Wind Filter 80 Hz + Adaptive Noise Floor:** Tambahkan filter *high-pass* 80 Hz dan *noise floor gate* adaptif (2 detik diam) agar embusan angin *outdoor* tidak memicu puncak perkusif palsu.
- [x] **`[SIG-04]` Kalibrasi Skala Fisik Head-to-Ankle, Camera Pitch & Framing Distance Warning:**
  - Baca `TYPE_GRAVITY` saat sesi Live dimulai untuk kompensasi proyeksi vertikal $1 / \cos(\theta)$.
  - Kunci faktor piksel→mm dari rasio *head-to-ankle* 1 detik berdiri tegak, dan tampilkan peringatan pra-latihan *"Move closer (2–3m) for best rope tracking"* jika tinggi *bounding box* tubuh `< 35%` tinggi layar.
- **`[SIG-05]` Kompensasi Bluetooth Audio Latency untuk Pacemaker:** Tambahkan opsi kalibrasi *Bluetooth Offset* (default `-150 ms` untuk TWS/earbuds) pada Audio Pacemaker (100–420 SPM) agar ketukan suara tetap sinkron dengan ketukan visual.
- **`[SIG-06]` Bilateral Asymmetry Index Kiri-Kanan:** Hitung selisih tinggi puncak *ankle* dan amplitudo *wrist* kiri vs kanan sebagai metrik kualitas teknik & pencegahan cedera pasca-latihan.
- **`[SIG-07]` Reusable `OrtSession`, Sidecar Telemetry Cache & SoC GPU Blacklist:** Format *sidecar*: biner datar `.jvxsidecar` bernama sama dengan video (header: versi skema, `dt` aktual, 20 channel), dibaca via `MappedByteBuffer`.
  - Pertahankan `OrtSession` selama layar Video Studio terbuka dan simpan *sidecar* pose/fitur saat rekam Live agar tidak mengekstrak ulang dari nol di Studio.
  - Arahkan GPU lawas (Mali/Adreno lama) langsung ke XNNPACK CPU tanpa jeda kompilasi shader.
- **`[SIG-08]` Active Learning Anonim ("Tandai Kesalahan Hitungan"):** Tambahkan tombol ekspor *keypoint tensor* anonim (tanpa video wajah) + timestamp koreksi di Video Studio untuk mengumpulkan *edge-case* training v19 secara aman privasi. Ekspor sebagai file `.jvxfix` (±1,5 detik, 20-channel, ~3 KB, tanpa video) via Share Intent (GitHub Issue / Telegram), hanya setelah persetujuan pengguna; tanpa QR.

---

## 3. Quick Wins Kamera, Optical Rope & Presisi Sub-Frame (`[CAM-*]`)

- **`[CAM-01]` Dynamic ROI Berbasis Keypoint Tumit + Temporal Differencing (`OpticalRopeTracker`):**
  - Geser kotak pindai tali mengikuti koordinat `heel`/`foot_index` (2–5 cm di bawah sol sepatu) di setiap frame.
  - Gunakan `Frame[t] - Frame[t-1]` hanya pada **Y-plane (luma) NV21** di ROI tumit (~120×60 = 7.200 byte, tanpa konversi RGB, buffer dialokasikan di awal / zero-GC) + *static background mask* 1 detik awal untuk menghilangkan *false positive* nat keramik dan menangkap tali tipis yang *motion blur*.
- **`[CAM-02]` Deteksi Trip Berbasis Jerk Analysis (Turunan Ketiga Ankle):** Tambahkan fitur *jerk* (perubahan akselerasi mendadak pada pergelangan kaki) untuk menolak *trip* secara instan tanpa menunggu jeda 1–2 detik *(bergantung pada `[AI-03]` & `[SIG-01]`)*.
- **`[CAM-03]` (v19.2, Opsional) Camera2Interop (60 FPS IJRU Sprint & Shutter Maksimal 1/100s):**
  - Di mode IJRU 30s Sprint, minta `CONTROL_AE_TARGET_FPS_RANGE = [60, 60]` (480×360) agar lompatan >300 SPM tertangkap 10–12 frame.
  - Di kondisi *low-light*, batasi `SENSOR_EXPOSURE_TIME <= 10 ms` (1/100s) dengan fallback aman ke Auto-AE untuk perangkat *Camera2 LEGACY*.
- **`[CAM-04]` Luma & Edge-Contrast Gate + Dataset "Skenario Neraka":** Tandai kanal `OpticalRopeTracker` sebagai *uncertain* saat kontras tepi ROI kaki terlalu rendah, dan tambahkan 5–10 video skenario ekstrem (>300 SPM, ruangan gelap 50–150 lux, tali PVC + matras + musik bass keras) ke `[AI-04]`.
- **`[CAM-05]` Parabolic Peak Interpolation (Presisi Sub-Frame):** Gunakan interpolasi parabolik 3 titik (`p[t-1], p[t], p[t+1]`) pada puncak probabilitas `JVX8`/`ONNX` untuk estimasi timestamp sub-frame (milidetik) dengan nol biaya training.

---

## 4. Quick Wins UI/UX Aplikasi Android (`[UI-*]`, Bahasa Inggris Internasional)

- **`[UI-01]` Label Bahasa Atlet di Video Studio:** Ganti `Fast 30fps` → `Quick Scan (Battery Saver)` dan `Heavy VAR` → `Pro Precision (Ref Mode)`; pindahkan ekspor `.ZIP Logs` mentah ke menu titik tiga (`⋮`) *Developer / Export Data*.
- **`[UI-02]` Glanceability Jarak 2–3 Meter & Audio Form Coaching:** Perbesar angka lompatan utama dengan kontras AMOLED (`#000000` + IceMint) dan sambungkan asimetri *wrist/ankle* (`[SIG-06]`) ke TTS ringan (*cooldown* 15–20 detik) + indikator kontras tali pra-latihan.
- **`[UI-03]` Umpan Balik Tracking Lost:** Tambahkan bingkai tepi layar oranye lembut + peringatan suara singkat (*"Feet out of frame, step back"*) saat tubuh/kaki keluar dari kamera.
- **`[UI-04]` Keamanan & Panduan Sinyal rPPG:** Tampilkan indikator stabilitas sinyal real-time (merah → hijau saat tekanan jari pas) dan matikan *torch/flash* otomatis tepat setelah 15 detik.
- **`[UI-05]` WakeLock & Orientation Lock Saat Countdown 3-2-1:** Aktifkan `FLAG_KEEP_SCREEN_ON` + kunci orientasi otomatis (`ActivityInfo.SCREEN_ORIENTATION_LOCKED`) saat *countdown* 3-2-1 dimulai agar MIUI/HyperOS tidak meredupkan layar dan rotasi tak sengaja tidak memutus CameraX.
- **`[UI-06]` Core-First UX & Peripheral Feature Freeze (Progressive Disclosure):** Bekukan penambahan fitur periferal baru selama siklus v19 dan pindahkan fitur sekunder (rPPG, 2P Battle, Pocket IMU, Ghost Rival) ke menu *Labs / Advanced* agar *Day-1 UX* pengguna baru fokus penuh pada 2 *core loop* utama (*1-Tap Live Workout* & *Video VAR Studio*) *(bergantung pada `[UI-01]`)*.
- **`[UI-07]` Skeleton 2D Core-Chain, Anti-Swap & Hologram Bot:** Fokus render ke 12–14 titik rantai kinetik inti (hapus wajah/jari, zero-GC pre-allocated `FloatArray`), kunci mirroring (`1f - x` hanya Live kamera depan) + offset `ContentScale.Fit`, tambahkan *Kinematic Continuity Guard* (anti limb-swap), color-coding Kiri (`#2EE59D`) vs Kanan (`#38BDF8`) + alert asimetri/trip, serta opasitas 50% pada avatar 3D (*Hologram Bot*) *(bergantung pada `[SIG-01]`, `[SIG-06]`, `[CAM-02]`)*.
- **`[UI-08]` Video Studio Ergonomics & Frame-Step VAR:** Sembunyikan baris skin avatar secara default (muncul saat `Bot` aktif), auto-hide sub-tab saat playback, tambah tombol `[-1 Frame]`/`[+1 Frame]` + *haptic tick* & marker trip/trik di timeline, urutkan 4 sub-tab prioritas atlet, dan hilangkan duplikasi persen analisis (`"Analyzing Video..."`) *(bergantung pada `[UI-01]`)*.
- **`[UI-09]` Export Modal Separation, HUD Presets & Safe-Zone Watermark (Media3):** Ganti `"Transparent Sticker"` → `"PNG Sticker"` (`maxLines = 1, softWrap = false`), pisahkan konten tab `[Photo]` vs `[Video]`, sediakan 3 preset posisi HUD (*Top-Stack*, *Bottom-Card*, *Minimal Corner*) + preview 1 frame, opsi `720p Fast Share` vs `1080p HQ` + ETA, serta watermark *Intro & Milestone Only* dengan Safe-Zone Padding (`>=48dp` atas, `>=16dp` kiri pada 9:16).

---

## 5. Quick Wins Repositori GitHub (`[REPO-*]`)

- **`[REPO-01]` Piramida Terbalik `README.md` & Maksimal 4 Badge:** 3 kalimat bahasa manusia + tombol **Download Latest APK** besar + GIF demo singkat (5–8 detik) + maksimal 4 badge bersih di atas; pindahkan detail arsitektur AI ke `docs/ARCHITECTURE.md`.
- **`[REPO-02]` Interactive Web Demo Tanpa Install APK:** Tambahkan tombol **"Try Live Sample Session in Browser"** di bagian atas `README.md` yang langsung membuka Web Telemetry Lab (GitHub Pages) dengan 1 contoh sesi IJRU 30s Sprint + grafik osiloskop VAR.
- **`[REPO-03]` Distribusi Otomatis Obtainium & Release Notes 2-Bagian:** Tambahkan konfigurasi **Obtainium** di `README.md` dan pisahkan Release Notes menjadi **What's New (For Athletes)** dan **Technical Changelog**.
- **`[REPO-04]` Rapikan Direktori Root Repo:** Pindahkan `ground_truth_all_videos.csv` dan `ground_truth_all_videos.json` dari root ke `training/dataset/` (serta sinkronkan path di script training).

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
4. **Multi-Task Sub-Frame Boundary Offset Regression Head:** Memaksa ganti format biner `JVX8 → JVX9` & *re-tuning* loss; digantikan oleh **Parabolic Peak Interpolation** (`[CAM-05]`, 5 baris kode, nol perubahan model).
5. **Dynamic RoI Cropping Manual pada Buffer `CameraX NV21`:** MediaPipe & ML Kit *stream mode* sudah memiliki internal RoI tracker; cropping manual berisiko memotong tangan/tali saat *wide swing*.
6. **Akselerometer Lantai (Getaran Mikro Hentakan Kaki):** Getaran lantai sangat tidak konsisten antar permukaan (keramik vs matras vs kayu) dan rentan memicu *false positive* saat HP bergoyang.
7. **Auto-DND Sistem Penuh (`ACCESS_NOTIFICATION_POLICY`):** Butuh izin sistem invasif; digantikan oleh **WakeLock + Orientation Lock (`[UI-05]`)** + *Audio Focus Guard*.
8. **Retroactive ONNX Look-Ahead 300 ms di Mode Live:** Menambah beban CPU/panas jika ONNX berjalan kontinu bersama ML Kit + CameraX; lebih bersih mengoptimalkan `JVX8` untuk Live dan ONNX penuh di Video Studio.
9. **Harmonic Phase-Locked Loop (PLL) Visual Tali & Class-Balanced Temporal MixUp 19 Trik:** Ditunda ke fase riset pasca-v19 karena butuh anotasi sudut tali 3D dan dataset trik langka yang memadai.
10. **Automated ONNX F1-Score CI Gate per PR & Kontribusi Non-Coder (`CONTRIBUTING.md`):** Ditunda ke fase komunitas setelah `[AI-04]` dan `[REPO-01]` selesai dibangun.
11. **Audio STFT 400 Hz sebagai Pengganti 60 FPS:** Melanggar konstanta STFT 200 Hz (hop 5 ms) & hot-path zero-GC, serta menambah beban CPU/panas di Helio G85.

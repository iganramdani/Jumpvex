# Quick Wins Engine v19 — Jumpvex AI, UI/UX & Repo Roadmap

Dokumen prioritas peningkatan **Jumpvex AI Engine v19**, **UI/UX Android**, dan **Repositori GitHub** berdasarkan audit teknis menyeluruh dan hasil pengujian nyata di perangkat (`v8.3.2`).

---

## 1. Quick Wins AI & Training (Prioritas Tinggi, Risiko Rendah)

1. **Keypoint Dropout Augmentation (`#16`) — VPS Trainer**
   - Tambahkan *random ankle/foot keypoint dropout* pada `apply_biomechanical_augment()` di [`train_v18.py`](../training/vm_pipeline/train_v18.py) agar model tetap akurat saat kaki tertutup celana longgar/rok.
2. **Cross-Modal Gating Saat Trip di `IjrcSpeedSprintEngine` (`#14`)**
   - Wajibkan konfirmasi fase vertikal *hip*/*ankle* (*kinematic phase lock*) agar suara tali saat tersandung (*trip*) tidak dihitung sebagai lompatan sah.
3. **Kompensasi Frame Drop Kamera dengan `dt` Aktual (`#18`)**
   - Hitung seluruh turunan kecepatan & akselerasi di `KinematicSignalExtractor` menggunakan selisih `timestampNs` aktual antar-frame agar tetap akurat saat FPS turun (18–22 FPS) karena HP panas.
4. **Strict Hold-Out Test Set (`#17`)**
   - Pisahkan **15–20 video baru** (outdoor, low-light, sudut & subjek baru) sebagai *strict hold-out test set* yang tidak pernah disentuh Optuna/training, hanya dijalankan sekali sebelum rilis mayor.
5. **Koreksi Kemiringan Kamera via Sensor Gravity di Live Workout (`#6`)**
   - Baca `TYPE_GRAVITY` saat sesi Live dimulai untuk mendapatkan sudut *pitch* $\theta$, lalu kompensasi proyeksi vertikal dengan $1 / \cos(\theta)$ untuk **Jump Height (cm)** & **RSI**.

---

## 2. Peningkatan Arsitektur Inti Engine v19 (Tahap Berikutnya)

6. **Domain Alignment ML Kit ↔ MediaPipe (`#1`)**
   - Tambahkan *Keypoint Affine Alignment* atau augmentasi jitter ML Kit agar fitur 20-channel Live/Fast 30fps sejajar dengan distribusi MediaPipe Heavy VAR.
7. **Sub-Band Audio Split 60–250 Hz vs 2.5–8 kHz (`#13`) & HPSS 9–11 Frame (`#15`)**
   - Pisahkan benturan sepatu (rendah) dari desingan tali PVC/speed rope (tinggi) untuk akurasi Double Under di atas matras karet, sekaligus pangkas latensi HPSS ~40%.
8. **Temporal Frame Differencing + Static Mask di `OpticalRopeTracker` (`#4`, `#5`)**
   - Gunakan `Frame[t] - Frame[t-1]` + *static background mask* 1 detik awal untuk menghilangkan *false positive* nat keramik sekaligus menangkap tali tipis yang *motion blur*.
9. **Memori Jangka Panjang `LiveCausalJvx9Core` (`#7`) & Fitur Trik Eksplisit (`#19`)**
   - Tambahkan 1 layer *lightweight causal GRU* (memori 10–15 detik) + fitur *Mid-Torso Cross Distance* & sudut lengan bawah untuk membedakan *Side Swing* vs *Criss-Cross* secara presisi.
10. **SoC GPU Blacklist (`#20`) & Auto-Calibration 5 Detik (`#11`)**
    - Langsung arahkan GPU lawas (Mali/Adreno lama) ke XNNPACK CPU tanpa jeda kompilasi shader, dan kalibrasi amplitudo dasar pengguna secara otomatis di 5 detik pertama.

---

## 3. Quick Wins UI/UX Aplikasi Android (Bahasa Inggris Internasional)

11. **Label Bahasa Atlet di Video Studio (`UI #4`)**
    - Ganti label teknis: `Fast 30fps` → `Quick Scan (Battery Saver)` dan `Heavy VAR` → `Pro Precision (Ref Mode)`.
    - Pindahkan ekspor `.ZIP Logs` mentah ke menu titik tiga (`⋮`) di bawah *Developer / Export Data*.
12. **Glanceability Jarak 2–3 Meter (`UI #3`)**
    - Perbesar angka penghitung lompatan utama hingga mendominasi layar saat sesi aktif dengan kontras tinggi (AMOLED `#000000` + IceMint) + TTS *pace* & *milestone*.
13. **Umpan Balik Tracking Lost (`UI #6`)**
    - Tambahkan bingkai tepi layar oranye lembut + peringatan suara singkat (*"Feet out of frame, step back"*) saat tubuh/kaki keluar dari kamera.
14. **Keamanan & Panduan Sinyal rPPG (`UI #5`)**
    - Tampilkan indikator stabilitas sinyal real-time (merah → hijau saat tekanan jari pas) dan matikan *torch/flash* otomatis tepat setelah 15 detik agar lensa tidak panas.
15. **WakeLock & Orientation Lock Saat Countdown 3-2-1 (`UI #7`)**
    - Aktifkan `FLAG_KEEP_SCREEN_ON` + kunci orientasi otomatis (`ActivityInfo.SCREEN_ORIENTATION_LOCKED`) begitu *countdown* 3-2-1 dimulai agar MIUI/HyperOS tidak meredupkan layar dan rotasi tak sengaja tidak memutus aliran CameraX di tengah lompatan.

---

## 4. Quick Wins Repositori GitHub (`iganramdani/Jumpvex`)

16. **Piramida Terbalik `README.md` & Maksimal 4 Badge (`Repo #1`, `#2`)**
    - **Atas:** 3 kalimat bahasa manusia + tombol **Download Latest APK** besar + GIF demo singkat (5–8 detik) + maksimal 4 badge bersih (*Release*, *License*, *Android 7.0+*, *Build*).
    - **Bawah / Terpisah:** Pindahkan detail arsitektur AI & benchmark mendalam ke `docs/ARCHITECTURE.md`.
17. **Interactive Web Demo Tanpa Install APK (`Repo #5`)**
    - Tambahkan tombol **"Try Live Sample Session in Browser"** di bagian atas `README.md` yang langsung membuka Web Telemetry Lab (GitHub Pages) dengan 1 contoh sesi IJRU 30s Sprint + grafik osiloskop VAR.
18. **Distribusi Otomatis Obtainium & Release Notes 2-Bagian (`Repo #3`)**
    - Tambahkan konfigurasi **Obtainium** di `README.md` agar pengguna Android mendapat update APK otomatis tanpa Play Store, serta pisahkan Release Notes menjadi **What's New (For Athletes)** dan **Technical Changelog**.
19. **Rapikan Direktori Root Repo (`Repo #4`)**
    - Pindahkan `ground_truth_all_videos.csv` dan `ground_truth_all_videos.json` dari root ke `training/dataset/` (serta sinkronkan path di script training).

---

## 5. Quick Wins Ketahanan Sinyal, Sinkronisasi & Infrastruktur v19

20. **One-Euro Filter pada Keypoint Kaki (`Arch #9`)**
    - Terapkan *Adaptive Low-Pass Filter* (halus saat diam, responsif saat lompat cepat) pada koordinat *ankle/heel* untuk menstabilkan **GCT ms** tanpa menambah latensi.
21. **Sinkronisasi Jam Tunggal & Hardware Audio Timestamp (`Arch #22`)**
    - Samakan seluruh timestamp `CameraX` dan `AudioRecord` menggunakan `SystemClock.elapsedRealtimeNanos()` + `AudioRecord.getTimestamp()` + `ImageProxy.imageInfo.timestamp` agar nol *clock drift* & memangkas jitter 15–40 ms.
22. **High-Pass Wind Filter 80 Hz + Adaptive Noise Floor (`Arch #24`)**
    - Tambahkan filter *high-pass* 80 Hz dan *noise floor gate* adaptif (2 detik diam) agar embusan angin *outdoor* tidak memicu puncak perkusif palsu.
23. **Kalibrasi Skala Fisik Head-to-Ankle & Framing Distance Warning (`Arch #10`)**
    - Kunci faktor piksel→mm dari rasio *head-to-ankle* 1 detik berdiri tegak, dan tampilkan peringatan pra-latihan *"Move closer (2–3m) for best rope tracking"* jika tinggi *bounding box* tubuh `< 35%` tinggi layar.
24. **Kompensasi Bluetooth Audio Latency untuk Pacemaker (`Arch #31`)**
    - Tambahkan opsi kalibrasi *Bluetooth Offset* (default `-150 ms` untuk TWS/earbuds) pada Audio Pacemaker (100–420 SPM) agar bunyi ketukan tetap sinkron dengan ketukan visual.
25. **Bilateral Asymmetry Index Kiri-Kanan (`Arch #29`)**
    - Hitung selisih tinggi puncak *ankle* dan amplitudo *wrist* kiri vs kanan sebagai metrik kualitas teknik & pencegahan cedera pasca-latihan.
26. **Reusable `OrtSession` & Sidecar Telemetry Cache (`Arch #1`, `#4`)**
    - Pertahankan `OrtSession` selama layar Video Studio terbuka (hindari alokasi/destroy C++ berulang) dan simpan *sidecar* pose/fitur saat rekam Live agar tidak mengekstrak ulang dari nol di Studio.
27. **Active Learning Anonim — "Tandai Kesalahan Hitungan" (`Arch #27`)**
    - Tambahkan tombol ekspor *keypoint tensor* anonim (tanpa video wajah) + timestamp koreksi di Video Studio untuk mengumpulkan *edge-case* training v19 secara aman privasi.

---

## 6. Quick Wins Skenario Ekstrem, Camera2Interop & Presisi Sub-Frame

28. **Dynamic ROI Berbasis Keypoint Tumit (`OpticalRopeTracker`)**
    - Geser kotak pindai tali mengikuti koordinat `heel`/`foot_index` (2–5 cm di bawah sol sepatu) di setiap frame agar tetap terkunci walau atlet bergeser maju/mundur.
29. **Deteksi Trip Berbasis Jerk Analysis (Turunan Ketiga Ankle)**
    - Tambahkan fitur *jerk* (perubahan akselerasi mendadak pada pergelangan kaki) untuk menolak *trip* secara instan tanpa menunggu jeda 1–2 detik.
30. **Parabolic Peak Interpolation (Presisi Sub-Frame Tanpa Ganti Model)**
    - Gunakan interpolasi parabolik 3 titik (`p[t-1], p[t], p[t+1]`) pada puncak probabilitas `JVX8`/`ONNX` untuk estimasi timestamp sub-frame (milidetik) dengan nol biaya training.
31. **Audio Form Coaching Real-Time & Indikator Kontras Tali Pra-Latihan**
    - Sambungkan asimetri *wrist/ankle* (`#25`) ke TTS ringan (*cooldown* 15–20 detik) dan tampilkan peringatan kontras tali sebelum mulai (*"Low rope contrast — using Pose + Audio mode"*).
32. **Camera2Interop: Kunci 60 FPS di Mode IJRU Sprint & Shutter Maksimal 1/100s**
    - Di mode IJRU 30s Sprint, minta `CONTROL_AE_TARGET_FPS_RANGE = [60, 60]` (480×360) agar lompatan >300 SPM tertangkap 10–12 frame.
    - Di kondisi *low-light*, batasi `SENSOR_EXPOSURE_TIME <= 10 ms` (1/100s) dengan fallback aman ke Auto-AE untuk perangkat *Camera2 LEGACY* agar *motion blur* tali hilang tanpa menambah beban CPU.
33. **Luma & Edge-Contrast Gate + Dataset "Skenario Neraka"**
    - Tandai kanal `OpticalRopeTracker` sebagai *uncertain* saat kontras tepi ROI kaki terlalu rendah, dan tambahkan 5–10 video skenario ekstrem (>300 SPM, ruangan gelap 50–150 lux, tali PVC + matras + musik bass keras) ke *strict hold-out* & dataset pengujian.

---

## 7. Sudah Selesai & Daftar Lengkap Kritik yang Dikecualikan (Beserta Alasan Teknis)

### A. Sudah Selesai di `v8.3.2`
- **Peak Clipping oleh `PoseStrideInterpolator`:** Dimatikan di Heavy VAR (paksa full 30 FPS MediaPipe Full GPU, nol interpolasi 15 FPS).
- **Kegagalan `IdleFrameGate` Memotong Frame Akhir:** Dimatikan di Heavy VAR agar ~2.25 detik (~68 frame) tidak lagi terbuang.
- **Soft Gaussian Peak Targets & Penghitung Utama ONNX:** `train_v18.py` sudah memakai *Soft Gaussian* (`0.45 / 1.0 / 0.45`) dan `studio_temporal_v18.onnx` (`98.51% Strict / 100.0% Vol`) sudah menjadi penghitung utama Heavy VAR.

### B. Dikecualikan / Ditolak (Beserta Alasan Teknis)
1. **Kuantisasi ONNX ke INT8 / FP16 & NNAPI/QNN Provider:**
   - *Alasan:* Model `studio_temporal_v18.onnx` hanya berukuran **178 KB** (~1–2% beban CPU; ~95% beban ada di MediaPipe Pose). Kuantisasi INT8 berisiko menurunkan *Strict Accuracy* `98.51%` demi penghematan waktu yang nyaris nol.
2. **Dynamic FPS / Frame-Skipping Adaptif saat Fase Melayang (Apex) pada `>39°C`:**
   - *Alasan:* Mengubah FPS naik-turun di tengah siklus lompatan merusak kontinuitas *receptive field* model temporal (`JVX8`/`ONNX`) dan berisiko mengulang *peak clipping*. Saat panas, lebih aman mematikan skeleton overlay atau menurunkan refresh UI.
3. **Dual-Microphone (`AudioSource.UNPROCESSED`) untuk Spatial Noise Cancellation:**
   - *Alasan:* Fragmentasi HAL Android sangat parah — mayoritas HP kelas menengah (termasuk MediaTek/Redmi) tidak mengekspos 2 kanal mikrofon independen ke aplikasi pihak ketiga. *High-Pass Wind Filter 80 Hz* + *Sub-Band Split* jauh lebih stabil di 100% perangkat.
4. **Multi-Task Sub-Frame Boundary Offset Regression Head:**
   - *Alasan:* Memaksa perubahan format biner `JVX8 → JVX9` dan *re-tuning* loss. Presisi sub-frame (ms) jauh lebih aman dicapai lewat **Parabolic Peak Interpolation** (`#30`, 5 baris kode, nol perubahan model).
5. **Dynamic RoI Cropping Manual pada Buffer NV21 (`<= 320px`):**
   - *Alasan:* MediaPipe & ML Kit *stream mode* sudah memiliki internal RoI tracker. Cropping manual NV21 berisiko memotong tangan/tali saat *wide swing* jika margin terlalu sempit.
6. **Akselerometer Lantai (Getaran Mikro Hentakan Kaki saat HP Disandarkan di Lantai):**
   - *Alasan:* Getaran lantai sangat tidak konsisten antar permukaan (keramik vs matras karet vs kayu) dan rentan memicu *false positive* saat HP bergoyang.
7. **Auto-DND Sistem Penuh (`ACCESS_NOTIFICATION_POLICY`):**
   - *Alasan:* Membutuhkan izin khusus sistem yang rumit bagi pengguna baru; digantikan dengan **WakeLock + Orientation Lock (`#15`)** + *Audio Focus Guard* yang langsung bekerja tanpa izin invasif.
8. **Retroactive ONNX Look-Ahead 300 ms di Mode Live:**
   - *Alasan:* Menjalankan ONNX secara kontinu bersamaan dengan ML Kit + CameraX di mode Live menambah beban CPU/panas; lebih bersih mengoptimalkan model causal `JVX8` (via Optuna v6 + Model Soups) untuk Live dan memakai ONNX penuh di Video Studio.
9. **Harmonic Phase-Locked Loop (PLL) Visual Tali & Class-Balanced Temporal MixUp 19 Trik:**
   - *Alasan:* Ditunda ke fase riset pasca-v19 karena membutuhkan anotasi sudut tali 3D dan dataset trik langka (*Triple Under*, *Toad*) yang cukup besar terlebih dahulu.
10. **Automated ONNX F1-Score CI Gate per PR & Kontribusi Non-Coder (`CONTRIBUTING.md`):**
    - *Alasan:* Ditunda ke fase komunitas setelah *Strict Hold-Out Test Set* (`#4`) dan *README Piramida Terbalik* (`#16`) selesai dibangun.


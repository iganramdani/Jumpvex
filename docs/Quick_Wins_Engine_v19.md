# Quick Wins Engine v19 — Jumpvex AI Roadmap

Dokumen ringkas prioritas peningkatan **Jumpvex AI Engine v19** berdasarkan audit teknis 20 poin dan hasil pengujian nyata di perangkat (`v8.3.2`).

---

## 1. Quick Wins Prioritas Tinggi (Dampak Besar, Risiko Rendah)

1. **Keypoint Dropout Augmentation (`#16`) — VPS Trainer**
   - **Masalah:** Celana longgar/rok membuat landmark *ankle* bergetar (jitter) atau hilang.
   - **Solusi:** Tambahkan *random ankle/foot keypoint dropout* pada `apply_biomechanical_augment()` di [`train_v18.py`](../training/vm_pipeline/train_v18.py) agar model belajar mengandalkan *hip*, *shoulder*, dan *wrist* saat kaki teroklusi.
   - **Keunggulan:** Tidak mengubah format model atau APK.

2. **Cross-Modal Gating Saat Trip di `IjrcSpeedSprintEngine` (`#14`)**
   - **Masalah:** Saat atlet tersandung (*trip*), suara tali menghantam kaki/lantai dihitung sebagai lompatan sah oleh detektor puncak audio.
   - **Solusi:** Wajibkan konfirmasi fase vertikal *hip*/*ankle* (*kinematic phase lock*) agar puncak audio acak saat *trip* ditolak.

3. **Kompensasi Frame Drop Kamera dengan `dt` Aktual (`#18`)**
   - **Masalah:** Saat HP panas, FPS kamera turun diam-diam dari 30 FPS ke 18–22 FPS sementara turunan kecepatan mengasumsikan `1/30` detik konstan.
   - **Solusi:** Hitung seluruh turunan kecepatan & akselerasi di `KinematicSignalExtractor` menggunakan selisih `timestampNs` aktual antar-frame.

4. **Strict Hold-Out Test Set (`#17`)**
   - **Masalah:** Tuning berulang di 115 video berisiko *validation leakage*.
   - **Solusi:** Pisahkan **15–20 video baru** (outdoor, low-light, sudut kamera & subjek baru) sebagai *strict hold-out test set* yang tidak pernah disentuh Optuna/training, hanya dijalankan sekali sebelum rilis mayor.

5. **Koreksi Kemiringan Kamera via Sensor Gravity di Live Workout (`#6`)**
   - **Masalah:** HP yang disandarkan mendongak di lantai mendistorsi tinggi lompatan (cm) dan RSI.
   - **Solusi:** Baca `TYPE_GRAVITY` saat sesi Live dimulai untuk mendapatkan sudut *pitch* $\theta$, lalu kompensasi proyeksi vertikal dengan $1 / \cos(\theta)$.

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

## 3. Sudah Selesai / Dikecualikan
- **Selesai di `v8.3.2`:** Full 30 FPS Heavy VAR tanpa *15 FPS stride peak clipping* (`#2`), `IdleFrameGate` dimatikan di Heavy VAR (`#9`), dan `studio_temporal_v18.onnx` sebagai penghitung utama.
- **Dikecualikan:** Kuantisasi ONNX INT8/FP16 (`#12`) tidak diperlukan karena ukuran `studio_temporal_v18.onnx` hanya **178 KB** (~1–2% beban CPU) dan berisiko menurunkan akurasi Strict `98.51%`.

---

## 4. Quick Wins UI/UX Aplikasi Android (Bahasa Inggris Internasional)

11. **Label Bahasa Atlet di Video Studio (`UI #4`)**
    - Ganti label teknis: `Fast 30fps` → `Quick Scan (Battery Saver)` dan `Heavy VAR` → `Pro Precision (Ref Mode)`.
    - Pindahkan ekspor `.ZIP Logs` mentah ke menu titik tiga (`⋮`) di bawah *Developer / Export Data*.

12. **Glanceability Jarak 2–3 Meter (`UI #3`)**
    - Perbesar angka penghitung lompatan utama hingga mendominasi layar saat sesi aktif dengan kontras tinggi (AMOLED `#000000` + IceMint).
    - Perkaya isyarat audio/TTS (*pace* & *milestone*) agar atlet tidak perlu melirik layar.

13. **Umpan Balik Tracking Lost (`UI #6`)**
    - Tambahkan bingkai tepi layar oranye lembut + peringatan suara singkat (*"Feet out of frame, step back"*) saat tubuh/kaki keluar dari kamera.

14. **Keamanan & Panduan Sinyal rPPG (`UI #5`)**
    - Tampilkan indikator stabilitas sinyal real-time (merah → hijau saat tekanan jari pas) dan matikan *torch/flash* otomatis tepat setelah 15 detik agar lensa tidak panas.

---

## 5. Quick Wins Repositori GitHub (`iganramdani/Jumpvex`)

15. **Piramida Terbalik `README.md` & Maksimal 4 Badge (`Repo #1`, `#2`)**
    - **Atas:** 3 kalimat bahasa manusia + tombol **Download Latest APK** besar + GIF demo singkat (5–8 detik) + maksimal 4 badge bersih (*Release*, *License*, *Android 7.0+*, *Build*).
    - **Bawah / Terpisah:** Pindahkan detail arsitektur AI & benchmark mendalam ke `docs/ARCHITECTURE.md`.

16. **Distribusi Otomatis Obtainium & Release Notes 2-Bagian (`Repo #3`)**
    - Tambahkan konfigurasi **Obtainium** di `README.md` agar pengguna Android mendapat update APK otomatis tanpa Play Store.
    - Pisahkan GitHub Release Notes menjadi **What's New (For Athletes)** dan **Technical Changelog**.

17. **Rapikan Direktori Root Repo (`Repo #4`)**
    - Pindahkan `ground_truth_all_videos.csv` dan `ground_truth_all_videos.json` dari root ke `training/dataset/` (serta sinkronkan path di script training).

---

## 6. Quick Wins Tambahan — Sinyal, Sinkronisasi & Infrastruktur v19

18. **One-Euro Filter pada Keypoint Kaki (`Arch #9`)**
    - Terapkan *Adaptive Low-Pass Filter* (halus saat diam, responsif saat lompat cepat) pada koordinat *ankle/heel* untuk menstabilkan **GCT ms** tanpa menambah latensi.

19. **Sinkronisasi Jam Tunggal Kamera ↔ Mikrofon (`Arch #22`)**
    - Samakan seluruh timestamp `CameraX` dan `AudioRecord` menggunakan `SystemClock.elapsedRealtimeNanos()` agar tidak terjadi *clock drift* pada sesi durasi >2 menit.

20. **High-Pass Wind Filter 80 Hz + Adaptive Noise Floor (`Arch #24`)**
    - Tambahkan filter *high-pass* 80 Hz dan *noise floor gate* adaptif (2 detik diam) agar embusan angin *outdoor* tidak memicu puncak perkusif palsu.

21. **Kalibrasi Skala Fisik Otomatis Head-to-Ankle (`Arch #10`)**
    - Kunci faktor konversi piksel→mm secara otomatis dari rasio *head-to-ankle* 1 detik berdiri tegak + tinggi badan pengguna agar metrik **Jump Height (cm)** akurat.

22. **Bilateral Asymmetry Index Kiri-Kanan (`Arch #29`)**
    - Hitung selisih tinggi puncak *ankle* dan amplitudo *wrist* kiri vs kanan (data sudah tersedia tiap frame) sebagai metrik kualitas teknik & pencegahan cedera pasca-latihan.

23. **Reusable `OrtSession` & Sidecar Telemetry Cache (`Arch #1`, `#4`)**
    - Pertahankan `OrtSession` selama layar Video Studio terbuka (hindari alokasi/destroy C++ berulang) dan simpan *sidecar* pose/fitur saat rekam Live agar tidak mengekstrak ulang dari nol di Studio.

24. **Active Learning Anonim — "Tandai Kesalahan Hitungan" (`Arch #27`)**
    - Tambahkan tombol ekspor *keypoint tensor* anonim (tanpa video wajah) + timestamp koreksi di Video Studio untuk mengumpulkan *edge-case* training v19 secara aman privasi.

---

## 7. Quick Wins — Skenario Ekstrem, Camera2Interop & Presisi Sub-Frame

25. **Dynamic ROI Berbasis Keypoint Tumit (`OpticalRopeTracker`)**
    - Geser kotak pindai tali mengikuti koordinat `heel`/`foot_index` (2–5 cm di bawah sol sepatu) di setiap frame agar tetap terkunci walau atlet bergeser maju/mundur.

26. **Hardware Audio Timestamp (`AudioRecord.getTimestamp()`)**
    - Lengkapi sinkronisasi jam tunggal (`#19`) dengan menghitung mundur *hardware clock* audio dari `AudioRecord.getTimestamp()` + `ImageProxy.imageInfo.timestamp` untuk memangkas jitter 15–40 ms.

27. **Deteksi Trip Berbasis Jerk Analysis (Turunan Ketiga Ankle)**
    - Tambahkan fitur *jerk* (perubahan akselerasi mendadak pada pergelangan kaki) untuk menolak *trip* secara instan tanpa menunggu jeda 1–2 detik.

28. **Parabolic Peak Interpolation (Presisi Sub-Frame Tanpa Ganti Model)**
    - Gunakan interpolasi parabolik 3 titik (`p[t-1], p[t], p[t+1]`) pada puncak probabilitas `JVX8`/`ONNX` untuk estimasi timestamp sub-frame (milidetik) dengan nol biaya training.

29. **Audio Form Coaching Real-Time & Indikator Kontras Tali Pra-Latihan**
    - Sambungkan asimetri *wrist/ankle* (`#22`) ke TTS ringan (*cooldown* 15–20 detik) dan tampilkan peringatan kontras tali sebelum mulai (*"Low rope contrast — using Pose + Audio mode"*).

30. **Camera2Interop: Kunci 60 FPS di Mode IJRU Sprint & Shutter Maksimal 1/100s**
    - Di mode IJRU 30s Sprint, minta `CONTROL_AE_TARGET_FPS_RANGE = [60, 60]` (480×360) agar lompatan >300 SPM tertangkap 10–12 frame.
    - Di kondisi *low-light*, batasi `SENSOR_EXPOSURE_TIME <= 10 ms` (1/100s) dengan fallback aman ke Auto-AE untuk perangkat *Camera2 LEGACY* agar *motion blur* tali hilang tanpa menambah beban CPU.

31. **Luma & Edge-Contrast Gate + Dataset "Skenario Neraka"**
    - Tandai kanal `OpticalRopeTracker` sebagai *uncertain* saat kontras tepi ROI kaki terlalu rendah agar model tidak tertipu noise.
    - Tambahkan 5–10 video skenario ekstrem (>300 SPM, ruangan gelap 50–150 lux, tali PVC + matras + musik bass keras) ke *strict hold-out* & dataset pengujian.




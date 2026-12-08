# Project 2: Stereo Camera (Pengolahan Citra dan Visi Komputer)

Implementasi sistem visi komputer berbasis **Stereo Vision** menggunakan bahasa pemrograman **Python 3.12** dan pustaka **OpenCV** (tanpa model *deep learning* seperti YOLO, TensorFlow, atau PyTorch) untuk mata kuliah **Pengolahan Citra dan Visi Komputer (PCV)**.

Aplikasi ini mengintegrasikan proses akuisisi kamera stereo, kalibrasi *checkerboard*, rektifikasi epipolar, estimasi *Disparity Map* dan rekonstruksi kedalaman 3D, deteksi manusia berbasis *Histogram of Oriented Gradients* (HOG), pengukuran jarak dan dimensi individu, pemantauan FPS *real-time*, serta perbandingan kuantitatif antara **Stereo Camera** dan **Single Camera**.

---

## Tujuan Proyek

1. Melakukan **kalibrasi Stereo Camera** menggunakan pola papan catur (*checkerboard*) serta menyimpan parameter intrinsik, ekstrinsik, dan matriks rektifikasi secara permanen.
2. Menghitung **jarak, tinggi, lebar**, dan mengevaluasi keterbatasan pengukuran **panjang/ketebalan (sumbu Z)** individu menggunakan data 3D hasil triangulasi stereo.
3. Menampilkan kinerja **FPS (*Frame Per Second*)** pemrosesan program secara langsung (*real-time*) pada setiap mode.
4. Membandingkan hasil pengukuran **Stereo Camera** dengan **Single Camera** (*monocular pinhole model*) secara berdampingan, dilengkapi opsi nilai pembanding meteran manual serta visualisasi grafik Matplotlib.

---

## Spesifikasi Lingkungan dan Perangkat Uji

| Komponen | Spesifikasi |
|---|---|
| Sistem Operasi | Windows 11 (64-bit) |
| Bahasa Pemrograman | Python 3.12 |
| Pustaka Utama | OpenCV (`>=4.10.0, <5.0.0`), NumPy, Matplotlib |
| Perangkat Kamera Uji | 2 unit USB Webcam EMEET SmartCam C960 4K (`left_index=2`, `right_index=3`) |
| Resolusi & Backend | `640 x 480` piksel per lensa, `30 FPS`, backend `DirectShow` (`cv2.CAP_DSHOW`) |
| Papan Kalibrasi | Checkerboard `9 x 6` sudut dalam (*inner corners*), sisi kotak `2.50 cm` (`0.025 m`) |

---

## Struktur Repositori

```text
.
├── main.py                                           # Menu utama terpadu & mode perbandingan Stereo vs Single
├── camera.py                                         # Manajemen input kamera (dual/side-by-side/top-bottom/SDK) & FPSCounter
├── calibration.py                                    # Kalibrasi checkerboard, simpan/muat .npz, & preview epipolar
├── stereo_vision.py                                  # Rektifikasi, StereoSGBM disparity map, & rekonstruksi 3D (Q)
├── person_measurement.py                             # Deteksi manusia OpenCV HOG + NMS & pengukuran dimensi 3D
├── single_camera.py                                  # Estimator monokuler Single Camera berbasis model pinhole
├── requirements.txt                                  # Daftar pustaka Python proyek
├── README.md                                         # Dokumentasi utama proyek
├── .gitignore
├── .gitattributes                                    # Konfigurasi Git LFS untuk file video demonstrasi (.mp4)
├── calibration_data/
│   └── stereo_calibration.npz                        # Hasil kalibrasi stereo fisik tersimpan (22 pasang citra)
└── dokumentasi/
    ├── Screenshot 2026-12-06 172929.png              # Dokumentasi Menu 2: Hasil Kalibrasi Stereo Camera
    ├── Screenshot 2026-12-06 173845.png              # Dokumentasi Menu 3: Peta Disparitas & Koordinat 3D
    ├── Screenshot 2026-12-06 174235.png              # Dokumentasi Menu 5: Pengukuran Individu Mode Single Camera
    ├── Screenshot 2026-12-06 175628.png              # Dokumentasi Menu 6: Perbandingan Stereo vs Single Camera
    └── Screen Recording 2026-12-06 180136.mp4        # Rekaman video demonstrasi keseluruhan program secara live
```

---

## Arsitektur dan Penjelasan Modul

| File | Tanggung Jawab Utama |
|---|---|
| `camera.py` | Memindai indeks kamera yang tersedia, membuka aliran kamera dalam mode `dual_index`, `side_by_side`, `top_bottom`, atau ekstensi `custom_sdk`, melakukan sinkronisasi dasar (`grab` diikuti `retrieve`), dan menghitung FPS real-time via `FPSCounter`. |
| `calibration.py` | Mendeteksi sudut dalam papan catur hingga tingkat sub-piksel (`cornerSubPix`), menghitung matriks kamera (`K_left`, `K_right`), koefisien distorsi, transformasi stereo (`R`, `T`, `E`, `F`), matriks rektifikasi (`R1`, `R2`, `P1`, `P2`, `Q`), menyimpan dan memverifikasi file `.npz`, serta menampilkan garis epipolar horizontal. |
| `stereo_vision.py` | Mengaplikasikan peta rektifikasi (`initUndistortRectifyMap` + `remap`), menghitung peta disparitas dengan `cv2.StereoSGBM_create`, mengonversi nilai fixed-point OpenCV (`/ 16.0`), serta merekonstruksi titik 3D `(X, Y, Z)` dalam meter menggunakan `cv2.reprojectImageTo3D`. |
| `person_measurement.py` | Menjalankan detektor manusia bawaan OpenCV (`cv2.HOGDescriptor` + `HOGDescriptor_getDefaultPeopleDetector`) dengan *Non-Maximum Suppression* (NMS), memisahkan *foreground* tubuh berdasarkan rentang kedalaman, lalu mengukur jarak (median torso), tinggi, lebar, dan status panjang sumbu Z. |
| `single_camera.py` | Mengukur estimasi jarak dan lebar dari satu lensa kamera menggunakan model proyeksi lubang jarum (*pinhole*) dengan parameter tinggi asumsi (`1.70 m` default) sebagai pembanding langsung terhadap metode stereo. |
| `main.py` | Mengorkestrasi seluruh fitur melalui menu interaktif `[0-7]`, termasuk mode perbandingan langsung Stereo vs Single Camera, pencatatan sampel dengan `[SPASI]`, komparasi referensi meteran manual, dan grafik batang Matplotlib. |

---

## Landasan Matematis Singkat dan Keterbatasan

### 1. Rekonstruksi Kedalaman Stereo
Pada pasangan citra stereo yang telah terektifikasi dengan panjang fokus bersama $f$ (piksel), jarak antar lensa (*baseline*) $B$ (meter), dan pergeseran horizontal piksel (*disparity*) $d = u_L - u_R$, kedalaman titik 3D dihitung dengan:

$$Z = \frac{f \cdot B}{d}, \quad X = \frac{(u - c_x) \cdot Z}{f}, \quad Y = \frac{(v - c_y) \cdot Z}{f}$$

### 2. Pengukuran Kamera Tunggal (Single Camera)
Kamera tunggal tidak dapat mengamati kedalaman metrik secara langsung (*scale ambiguity*), sehingga memerlukan masukan tinggi referensi asumsi $H_{\text{asumsi}}$:

$$Z_{\text{single}} = \frac{f_y \cdot H_{\text{asumsi}}}{h_{\text{bbox}}}, \quad W_{\text{single}} = \frac{w_{\text{bbox}} \cdot Z_{\text{single}}}{f_x}$$

### 3. Keterbatasan Pengukuran Panjang/Ketebalan Tubuh (Sumbu Z)
Dari satu sudut pandang Stereo Camera (misalnya tampak depan), sisi belakang tubuh tertutup oleh tubuh sendiri (*self-occlusion*). Oleh karena itu, ketebalan penuh tubuh arah depan-belakang tidak dapat diukur secara valid tanpa kamera tambahan dari sudut samping atau atas. Program menandai panjang penuh sebagai `N/A (Oklusi 1 sudut)` sambil tetap menampilkan variasi kedalaman permukaan depan yang benar-benar terbaca (`tampak Z`).

---

## Ringkasan Hasil Kalibrasi Tersimpan

Data kalibrasi fisik tersimpan pada `calibration_data/stereo_calibration.npz` dengan hasil sebagai berikut:

| Parameter | Nilai Hasil Kalibrasi |
|---|---|
| Waktu Kalibrasi | `2026-12-06T17:29:00` |
| Resolusi Citra | `640 x 480` piksel |
| Pola Checkerboard | `9 x 6` sudut dalam (sisi kotak `2.50 cm`) |
| Jumlah Pasangan Gambar | `22` pasang |
| RMS Error Kamera Kiri | `1.7036` piksel |
| RMS Error Kamera Kanan | `1.7258` piksel |
| RMS Error Stereo | `1.8660` piksel |
| Baseline ($B$) | `0.1122 m` (`11.22 cm`) |
| Vektor Translasi ($T$) | `[-0.10878, 0.00189, 0.02730]` meter |
| Intrinsik Kiri (`K_left`) | `fx = 429.17 px`, `fy = 427.81 px`, `cx = 309.24`, `cy = 223.75` |
| Intrinsik Kanan (`K_right`) | `fx = 456.10 px`, `fy = 456.18 px`, `cx = 309.39`, `cy = 218.93` |

---

## Dokumentasi Pengujian Live

Seluruh bukti pengujian langsung dengan perangkat keras fisik tersimpan pada folder `dokumentasi/`.

### 1. Menu 2 — Kalibrasi Stereo Camera (Checkerboard)
Menampilkan proses kalibrasi menggunakan 22 pasang citra checkerboard `9 x 6`, ringkasan parameter intrinsik/ekstrinsik, baseline `11.22 cm`, dan verifikasi penyimpanan file `calibration_data/stereo_calibration.npz`.

![Demonstrasi Menu 2 - Kalibrasi Stereo Camera](dokumentasi/Screenshot%202026-12-06%20172929.png)

### 2. Menu 3 — Peta Disparitas dan Rekonstruksi Koordinat 3D
Menampilkan citra kiri terektifikasi berdampingan dengan peta disparitas berwarna (`StereoSGBM`), FPS `19.7`, baseline `11.22 cm`, serta pembacaan koordinat 3D langsung pada titik bidik tengah (`Z=0.66m`, `X=-0.17m`, `Y=+0.03m`).

![Demonstrasi Menu 3 - Peta Disparitas dan Kedalaman 3D](dokumentasi/Screenshot%202026-12-06%20173845.png)

### 3. Menu 5 — Pengukuran Individu Mode Single Camera
Menampilkan deteksi manusia OpenCV HOG (`score 0.76`) pada satu kamera (`FPS: 19.9`) dengan model *pinhole* menggunakan tinggi asumsi, serta status `N/A` untuk dimensi panjang 3D akibat ketiadaan data kedalaman stereo.

![Demonstrasi Menu 5 - Single Camera Mode](dokumentasi/Screenshot%202026-12-06%20174235.png)

### 4. Menu 6 — Perbandingan Stereo Camera vs Single Camera
Menampilkan evaluasi langsung antara pengukuran **Stereo Camera**, **Single Camera**, selisih keduanya (`SELISIH`), nilai pembanding **Manual (Meteran)**, FPS `15.1`, serta pencatatan multi-sampel (`Sampel #1` hingga `Sampel #3`) di terminal.

![Demonstrasi Menu 6 - Perbandingan Stereo vs Single Camera](dokumentasi/Screenshot%202026-12-06%20175628.png)

### 5. Video Demonstrasi Keseluruhan Live
Rekaman layar lengkap demonstrasi seluruh alur program secara *live* di laboratorium tersimpan di folder `dokumentasi/`:

- [Video Demonstrasi Keseluruhan Live (`Akses File di Google Drive
`)](dokumentasi/https://drive.google.com/file/d/14makCCYlPPxFEYDi4CARFefaP3AWjWtS/view?usp=sharing)

---

## Cara Instalasi dan Menjalankan Program

### 1. Prasyarat
Pastikan **Python 3.12** (64-bit) sudah terinstal dan terdaftar di `PATH`:

```powershell
python --version
```

### 2. Buat dan Aktifkan Virtual Environment
Jalankan di terminal PowerShell (atau terminal VS Code) dari root folder proyek:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Jika PowerShell menolak eksekusi skrip aktivasi, jalankan sekali saja:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\venv\Scripts\Activate.ps1
```

### 3. Instalasi Dependensi

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Catatan penting: `opencv-python` dibatasi pada rentang `>=4.10.0, <5.0.0` agar modul `cv2.HOGDescriptor` dan `cv2.HOGDescriptor_getDefaultPeopleDetector()` tersedia penuh pada paket utama.

### 4. Menjalankan Aplikasi

```powershell
python main.py
```

Pilihan menu pada `main.py`:

| Menu | Deskripsi Fitur |
|---|---|
| `1` | Cek dan Preview Stereo Camera (Kiri/Kanan + FPS) |
| `2` | Kalibrasi Stereo Camera (Checkerboard) |
| `3` | Preview Peta Disparitas dan Kedalaman 3D |
| `4` | Pengukuran Individu — Mode Stereo Camera (+ FPS) |
| `5` | Pengukuran Individu — Mode Single Camera (+ FPS) |
| `6` | Perbandingan Stereo Camera vs Single Camera (+ Tabel & Grafik Matplotlib) |
| `7` | Lihat Ringkasan Kalibrasi Tersimpan |
| `0` | Keluar |

Setiap modul juga dapat dijalankan secara mandiri untuk pengujian terpisah:
- `python camera.py`
- `python calibration.py`
- `python stereo_vision.py`
- `python person_measurement.py`
- `python single_camera.py`

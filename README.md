# Tugas CPMK 4 — Computational Photography (Track I: Image Inpainting)

- **Mata Kuliah:** EA234503 Visi Komputer
- **NRP:** `5054241026`
- **3 Digit Terakhir (`D3 D2 D1`):** `0 2 6`

## Penugasan Berbasis NRP
- **`D1 = 6` (Genap) → Track I: Image Inpainting**
  - Baseline klasik: `cv2.inpaint` Telea (`cv2.INPAINT_TELEA`)
  - Baseline deep learning: LaMa Pretrained (`simple-lama-inpainting`)
- **`D2 = 2` (`2 mod 3 = 2`) → Metode Pembanding Wajib:**
  - Inpainting *patch-based* sederhana buatan sendiri (pencarian *patch* SSD + pengisian dari tepi ke dalam)
- **`D3 = 0` (`0 mod 3 = 0`) → Variasi Eksperimen:**
  - *Mask* persegi dengan rasio luas **10%, 25%, dan 40%** (diuji pada **5 random seed**: `42, 123, 456, 789, 2026`)

---

## Arsitektur Proyek (Clean Architecture & Design Patterns)

```text
├── data/
│   ├── raw/                  # 10 foto asli (EXIF utuh, tidak diubah)
│   └── mark nrp/             # 10 foto pendamping dengan kertas NRP + tanggal
├── src/
│   ├── domain/               # Entities & abstract interfaces (tanpa dependensi framework)
│   ├── application/          # Use cases (RunBenchmarkUseCase, RunSingleInpaintUseCase)
│   └── infrastructure/       # Concrete adapters:
│       ├── io/               # LocalImageRepository (resize max_side=512, kelipatan 8)
│       ├── masks/            # SquareMaskGenerator (Strategy)
│       ├── inpainters/       # Telea, PatchSsd, LaMa (Strategy) + InpainterFactory (Factory)
│       ├── metrics/          # PSNR, SSIM, LPIPS (full image & masked region)
│       └── visualization/    # Grid perbandingan, zoom batas mask, grafik ablation
├── run_all.py                # Reproduksi satu perintah seluruh eksperimen dari data/raw/
├── demo.py                   # CLI Live Demo untuk citra dan mask baru
├── app.py                    # Streamlit UI Live Demo interaktif
├── notebook.ipynb            # Notebook siap jalan di Kaggle (GPU T4)
├── HIPOTESIS.md              # Hipotesis sebelum eksperimen
├── LOGBOOK.md                # Catatan progres mingguan
└── AI_DECLARATION.md         # Deklarasi penggunaan AI
```

**Design Patterns yang digunakan:**
1. **Strategy Pattern:** `Inpainter`, `MaskGenerator`, dan `MetricEvaluator` di `src/domain/interfaces.py` sehingga setiap metode inpainting dapat ditukar/ditambah tanpa mengubah layer `application`.
2. **Factory Pattern:** `InpainterFactory` di `src/infrastructure/inpainters/factory.py` untuk menginstansiasi metode berdasarkan nama (`telea`, `patch_ssd`, `lama`).
3. **Repository Pattern:** `LocalImageRepository` memisahkan pembacaan & *preprocessing* citra dari logika eksperimen.

---

## Cara Menjalankan

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Reproduksi Seluruh Eksperimen (`run_all.py`)
```bash
python run_all.py
```
Seluruh tabel (`metrics_raw.csv`, `metrics_summary.csv`, `ablation_results.csv`), grafik (`ablation_plot.png`), grid perbandingan (`outputs/grids/`), dan paket survei (`outputs/survey/`) akan dihasilkan otomatis dari `data/raw/`. Bobot pretrained LaMa diunduh otomatis saat pertama kali dijalankan (tidak di-*commit* ke Git).

### 3. Live Demo CLI (`demo.py`)
```bash
python demo.py --image path/to/image.jpg --mask path/to/mask.png --patch-size 9 --telea-radius 3
```

### 4. Live Demo Interaktif (`app.py` — Streamlit)
```bash
streamlit run app.py
```

### 5. Eksekusi di Kaggle (`notebook.ipynb`)
Upload folder repo / dataset ke Kaggle, aktifkan **GPU T4**, lalu buka dan jalankan seluruh sel di `notebook.ipynb`.

---

## Hasil Eksperimen & Analisis Mandiri

### 1. Ringkasan Hasil Kuantitatif & Survei

**A. Metrik Kuantitatif (10 Foto × 5 Random Seed, Mean ± Std)**

Perangkat: `telea` & `patch_ssd` pada `cpu`, `lama` pada `cuda` (Kaggle GPU). Sumber: `outputs/metrics_summary.csv`.

| Mask | Metode | PSNR Mask (dB) ↑ | SSIM Mask ↑ | LPIPS Mask ↓ | PSNR Full ↑ | SSIM Full ↑ | LPIPS Full ↓ | Waktu (detik) ↓ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10%** | `lama` | 22.81 ± 6.89 | 0.6754 ± 0.2351 | 0.2002 ± 0.1202 | 32.84 ± 6.89 | 0.9660 ± 0.0245 | 0.0242 ± 0.0133 | 0.275 ± 0.322 |
| **10%** | `telea` | 18.84 ± 4.97 | 0.6044 ± 0.2223 | 0.5421 ± 0.1494 | 28.87 ± 4.97 | 0.9587 ± 0.0232 | 0.0676 ± 0.0212 | 0.016 ± 0.005 |
| **10%** | `patch_ssd` | 17.25 ± 6.03 | 0.5228 ± 0.2677 | 0.4493 ± 0.1918 | 27.28 ± 6.03 | 0.9488 ± 0.0283 | 0.0664 ± 0.0259 | 19.891 ± 0.303 |
| **25%** | `lama` | 19.45 ± 5.82 | 0.6103 ± 0.2269 | 0.3294 ± 0.1468 | 25.47 ± 5.82 | 0.8983 ± 0.0592 | 0.0965 ± 0.0422 | 0.215 ± 0.015 |
| **25%** | `telea` | 17.19 ± 4.89 | 0.5772 ± 0.2135 | 0.5866 ± 0.1495 | 23.21 ± 4.89 | 0.8897 ± 0.0558 | 0.1754 ± 0.0488 | 0.032 ± 0.002 |
| **25%** | `patch_ssd` | 14.86 ± 4.71 | 0.4894 ± 0.2452 | 0.5267 ± 0.1559 | 20.88 ± 4.71 | 0.8644 ± 0.0644 | 0.1714 ± 0.0506 | 48.347 ± 0.523 |
| **40%** | `lama` | 18.25 ± 5.32 | 0.6015 ± 0.2270 | 0.4075 ± 0.1494 | 22.23 ± 5.32 | 0.8339 ± 0.0946 | 0.1790 ± 0.0654 | 0.212 ± 0.016 |
| **40%** | `telea` | 16.85 ± 4.69 | 0.5851 ± 0.2145 | 0.6148 ± 0.1494 | 20.82 ± 4.69 | 0.8269 ± 0.0895 | 0.2772 ± 0.0716 | 0.048 ± 0.003 |
| **40%** | `patch_ssd` | 14.55 ± 4.42 | 0.4992 ± 0.2472 | 0.5636 ± 0.1312 | 18.53 ± 4.42 | 0.7880 ± 0.1034 | 0.2710 ± 0.0641 | 76.271 ± 0.868 |

**B. Hasil Survei Evaluasi Kualitatif Buta (17 Responden, 85 Suara)**

| Soal | Gambar | Suara LaMa | Suara Patch-SSD | Suara Telea | Total |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Soal 1 | `20261211_000806` | 17 | 0 | 0 | 17 |
| Soal 2 | `20261211_000831` | 16 | 1 | 0 | 17 |
| Soal 3 | `20261211_000850` | 17 | 0 | 0 | 17 |
| Soal 4 | `20261211_000907` | 17 | 0 | 0 | 17 |
| Soal 5 | `20261211_000919` | 17 | 0 | 0 | 17 |
| **TOTAL** | — | **84 (98,82%)** | **1 (1,18%)** | **0 (0,00%)** | **85** |

### 2. Perbandingan Hipotesis vs. Hasil

1. **Hipotesis 1 (LaMa):**
   - **Status:** Benar
   - **Alasan & bukti data:** Terbukti dari hasil visual dan survei (84 dari 85 suara / 98,82%) bahwa LaMa menghasilkan gambar yang paling mirip dengan *ground truth* dibandingkan dua metode lainnya, sekaligus unggul pada seluruh metrik kuantitatif (PSNR, SSIM, dan LPIPS) di semua rasio *mask*.
2. **Hipotesis 2 (Patch-Based SSD):**
   - **Status:** Benar
   - **Alasan & bukti data:** Pada foto garis lantai dan gorden dengan *mask* 10%, hasilnya cukup baik dan mendekati LaMa. Namun, ketika ukuran *mask* diperbesar menjadi 25%–40%, muncul duplikasi (*ghosting*) yang merusak kualitas gambar.
3. **Hipotesis 3 (`cv2.inpaint` Telea):**
   - **Status:** Benar
   - **Alasan & bukti data:** Berdasarkan tabel perbandingan di atas, Telea terbukti menjadi metode dengan waktu eksekusi tercepat di seluruh rasio *mask* (0,016–0,048 detik/citra) dibandingkan LaMa dan Patch-Based SSD.

### 3. Analisis Kasus Gagal (≥ 3 Kasus)

1. **Kasus 1 — `20261211_000806_mask40.png`**
   - **Metode:** `patch_ssd`
   - **Yang terlihat (termasuk pada zoom batas mask):** Teks `"CERTIFICATE"` di tepi atas terduplikasi berulang ke arah bawah dan sisi bingkai terus memanjang tanpa menutup di bagian bawah.
   - **Penyebab teoritis:** *Ghosting* / *texture repetition* dan *error propagation* (pencarian SSD secara *greedy* menyalin pola tepi secara berulang dari luar ke dalam tanpa prioritas arah struktur).
   - **Usulan perbaikan:** Menambahkan bobot prioritas struktur (*isophote* + *confidence term* seperti metode Criminisi) atau memperkecil ukuran *mask*.
2. **Kasus 2 — `20261211_000806_mask40.png`**
   - **Metode:** `telea`
   - **Yang terlihat (termasuk pada zoom batas mask):** Bagian *mask* tampak *blur* menyilang membentuk pola X dan garis bingkai bawah sertifikat terputus/hilang.
   - **Penyebab teoritis:** *Blur* difusi lokal (*over-smoothing*) dan *structural discontinuity* (metode *Fast Marching* hanya menyebarkan rata-rata berbobot piksel tetangga secara lokal sehingga gagal mempertahankan detail dan tepi pada *mask* besar).
   - **Usulan perbaikan:** Menggunakan metode *inpainting* berbasis tekstur atau *deep learning* (seperti LaMa) untuk lubang berukuran besar, atau membatasi Telea hanya untuk goresan/mask kecil.
3. **Kasus 3 — `20261211_001008_mask25.png`**
   - **Metode:** `lama`
   - **Yang terlihat (termasuk pada zoom batas mask):** Bagian bawah botol Nivea terpotong/hilang setengah (tertutup sambungan meja kayu) dan logo biru pada *tumbler* hitam hilang menjadi hitam polos.
   - **Penyebab teoritis:** *Semantic inconsistency* / *object erasure* (*context ambiguity*) — karena seluruh bagian bawah objek dan logo tertutup *mask*, konteks di luar *mask* tidak cukup sehingga model menganggapnya sebagai kelanjutan latar belakang.
   - **Usulan perbaikan:** Memperkecil cakupan *mask* agar struktur bawah objek masih tersisa sebagai konteks, atau menggunakan model generatif berbasis *diffusion* / panduan tepi (*edge guidance*).

### 4. Interpretasi Ablation Study (`patch_size` pada Mask 25%)

| `patch_size` | PSNR Mask (dB) ↑ | SSIM Mask ↑ | LPIPS Mask ↓ | Waktu (detik) ↓ |
| :---: | :---: | :---: | :---: | :---: |
| **5** | 15.5715 | 0.4461 | 0.6067 | 128.37 |
| **9** | 15.3417 | 0.5173 | 0.5893 | 48.46 |
| **13** | 15.1350 | 0.4835 | 0.5922 | 28.26 |
| **17** | 14.9735 | 0.4608 | 0.6198 | 17.53 |

![Ablation Study](outputs/ablation_plot.png)

- **Interpretasi:** Terdapat *trade-off* yang jelas antara ukuran *patch*, kualitas rekonstruksi, dan waktu proses:
  - **`patch_size = 5`** menghasilkan PSNR tertinggi (15,57 dB), tetapi SSIM terendah (0,4461) dan waktu proses **paling lama (128,37 detik)** karena jumlah iterasi pengisian jauh lebih banyak.
  - **`patch_size = 9`** menjadi konfigurasi **paling seimbang/optimal** secara struktur dan perseptual, meraih **SSIM tertinggi (0,5173)** dan **LPIPS terendah/terbaik (0,5893)** dengan waktu proses turun lebih dari 60% menjadi **48,46 detik**.
  - **`patch_size = 13` dan `17`** memang mempercepat eksekusi (28,26 s dan 17,53 s), namun seluruh metrik kualitas menurun (pada `patch_size = 17`, PSNR turun ke 14,97 dB, SSIM turun ke 0,4608, dan LPIPS naik ke 0,6198) karena ukuran *patch* yang terlalu besar kurang fleksibel mengikuti detail dan batas lokal di sekitar lubang.

---

## Pernyataan Izin Foto
Seluruh 10 foto di `data/raw/` dipotret sendiri menggunakan kamera ponsel pribadi (EXIF utuh) di lingkungan kampus ITS dan/atau lingkungan pribadi. Tidak ada wajah orang lain tanpa izin di dalam dataset (apabila terdapat subjek orang lain, seluruh pihak terkait telah memberikan izin).

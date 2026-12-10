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

## Pernyataan Izin Foto
Seluruh 10 foto di `data/raw/` dipotret sendiri menggunakan kamera ponsel pribadi (EXIF utuh) di lingkungan kampus ITS dan/atau lingkungan pribadi. Tidak ada wajah orang lain tanpa izin di dalam dataset (apabila terdapat subjek orang lain, seluruh pihak terkait telah memberikan izin).

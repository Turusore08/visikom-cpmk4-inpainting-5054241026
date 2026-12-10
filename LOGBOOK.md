# Logbook Pengerjaan Tugas CPMK 4 (NRP 5054241026)

| Tanggal | Apa yang Dicoba | Hasil Singkat | Keputusan Berikutnya |
| :--- | :--- | :--- | :--- |
| **10 Des 2026** | Menghitung penugasan NRP (`026` → Track I, Telea vs. LaMa vs. Patch-Based SSD, mask persegi 10/25/40%) dan merumuskan prediksi awal. | File `HIPOTESIS.md` selesai ditulis dan di-*commit* sebelum eksperimen dimulai (`c0f25f6`). | Mengambil 10 foto asli + 10 foto pendamping frame NRP dengan EXIF utuh. |
| **11 Des 2026** | Memotret 10 foto personal (`4000×2250`, Samsung Galaxy A34 5G) beserta 10 foto frame NRP + tanggal; memastikan ada ≥2 foto bertekstur dan ≥1 foto struktur garis tegas. | 10 foto di `data/raw/` dan 10 foto di `data/mark nrp/` terverifikasi memiliki EXIF utuh. | Membangun arsitektur kode bersih (`src/`), `run_all.py`, `demo.py`, `app.py`, dan `notebook.ipynb`. |
| **11 Des 2026** | Implementasi Clean Architecture + Strategy/Factory pattern serta uji awal `TeleaInpainter` dan `PatchSsdInpainter` pada mask 10% & 40% (`512×288`). | Ditemukan bug *view* NumPy pada `fill_mask` di `PatchSsdInpainter` saat pengujian dan langsung diperbaiki dengan `.copy()`. Telea ~0.01–0.02s, Patch-SSD ~15s (10%) dan ~64s (40%). | Menjalankan eksperimen penuh 5 *random seed* + *ablation study* di Kaggle GPU, lalu melakukan survei ≥5 responden dan analisis 3 kasus gagal. |
| *(Minggu depan)* | *(Isi setelah menjalankan `notebook.ipynb` di Kaggle, survei 5 responden, dan analisis 3 kasus gagal)* | — | — |

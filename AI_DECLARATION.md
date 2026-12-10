# AI Usage Declaration (`AI_DECLARATION.md`)

Sesuai kebijakan tugas CPMK 4, berikut deklarasi penggunaan alat AI selama pengerjaan proyek. Seluruh analisis kasus gagal, perbandingan hipotesis vs. hasil, dan pemahaman kode dilakukan serta dipertanggungjawabkan secara mandiri.

| Alat | Tujuan | Prompt Utama | Bagian dari AI | Yang Anda Ubah |
| :--- | :--- | :--- | :--- | :--- |
| Antigravity AI (Gemini) | Memahami persyaratan tugas CPMK 4 dan mendiskusikan struktur `HIPOTESIS.md` | *"Baca Tugas_CPMK4_Visi_Komputer.pdf ini disuruh apa? aku NRP 5054241026"* & diskusi hipotesis | Saran penambahan prediksi metrik per kuantitatif (PSNR/SSIM/LPIPS) pada `HIPOTESIS.md` | Tiga poin hipotesis utama ditulis sendiri sesuai pemahaman teori sebelum eksperimen. |
| Antigravity AI (Gemini) | Merancang struktur Clean Architecture, *design pattern*, dan kerangka modul kode (`src/`, `run_all.py`, `demo.py`, `app.py`, `notebook.ipynb`) | *"aku ingin agar kamu bisa membuat clean direktori dan clean architecture. dan terapkan design pattern."* | Struktur `src/domain`, `src/application`, `src/infrastructure`, serta implementasi awal `PatchSsdInpainter`, `ImageMetricEvaluator`, dan entrypoints | Menyesuaikan ukuran *resize* (`max_side=512`, kelipatan 8), menambahkan 5 *random seed*, serta menguji dan memperbaiki bug pada `PatchSsdInpainter`. |

---

## Contoh Kesalahan / Ketidaktepatan AI & Cara Perbaikannya

- **Masalah yang muncul:** Pada implementasi awal `PatchSsdInpainter` di [src/infrastructure/inpainters/patch_ssd_inpainter.py](src/infrastructure/inpainters/patch_ssd_inpainter.py), variabel `fill_mask = hole[y1:y2, x1:x2]` dibuat sebagai *NumPy array view* (bukan salinan). Akibatnya, saat baris berikutnya menjalankan `hole[y1:y2, x1:x2][fill_mask] = False`, isi `fill_mask` ikut berubah menjadi `False` semua sehingga `known[y1:y2, x1:x2][fill_mask] = True` tidak pernah memperbarui matriks `known`.
- **Cara mendeteksi:** Terdeteksi saat menjalankan pengujian langsung pada foto `data/raw/` dengan mask 10%, yang memunculkan error `ValueError: attempt to get argmax of an empty sequence` pada pencarian batas lubang (`boundary`).
- **Cara memperbaiki:** Mengubah baris tersebut menjadi `fill_mask = hole[y1:y2, x1:x2].copy()` agar masker pengisian tidak ikut termutasi sebelum `known` diperbarui, lalu menguji ulang pada mask 10% dan 40% hingga berjalan tanpa error.

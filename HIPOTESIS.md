# Hipotesis Eksperimen Image Inpainting

- **NRP:** 5054241026
- **Track:** Track I — Image Inpainting
- **Metode:** `cv2.inpaint` Telea vs. LaMa Pretrained vs. Patch-Based SSD (buatan sendiri)
- **Variasi Mask:** Mask persegi rasio luas 10%, 25%, dan 40%
- **Ditulis sebelum eksperimen:** 10 Desember 2026

---

## Hipotesis Utama

1. **LaMa (Baseline Deep Learning)** diprediksi menjadi metode paling unggul secara keseluruhan—terutama pada *mask* besar (25%–40%) dan area yang memotong struktur bangunan/garis—karena arsitekturnya (*Fast Fourier Convolutions*) memiliki pemahaman konteks gambar secara global serta dilatih dengan *perceptual/adversarial loss*, bukan sekadar meniru piksel di tepi lubang.
2. **Patch-Based SSD (Buatan Sendiri)** diprediksi mampu menghasilkan tekstur yang tajam dan mendekati kualitas LaMa pada *mask* kecil (10%) di area bertekstur seragam (seperti rumput atau tembok bata) karena menyalin piksel asli dari gambar yang sama. Namun, pada *mask* besar (25%–40%) dan struktur garis lurus, hasilnya diprediksi mengalami patahan atau duplikasi berulang (*ghosting*) karena pengisian dilakukan dari tepi ke dalam tanpa prioritas struktur, serta waktu prosesnya menjadi yang paling lambat.
3. **`cv2.inpaint` Telea (Baseline Klasik)** diprediksi menjadi metode dengan waktu eksekusi tercepat, tetapi kualitas visualnya paling rendah karena metode *Fast Marching Method* hanya menyebarkan dan merata-ratakan nilai piksel tetangga secara lokal sehingga bagian tengah *mask* persegi akan terlihat buram (*blur*).

## Prediksi Metrik Kuantitatif

- **LPIPS (kemiripan perseptual):** **LaMa** diprediksi unggul paling jauh dibanding dua metode lainnya di seluruh ukuran *mask*, karena paling mampu menjaga struktur semantik dan ketajaman yang realistis.
- **PSNR & SSIM:** **LaMa** diprediksi tetap unggul secara rata-rata, tetapi pada *mask* kecil (10%) di area bertekstur seragam, selisihnya dengan **Patch-Based SSD** diprediksi lebih tipis karena metrik PSNR/SSIM sensitif terhadap kecocokan nilai piksel lokal.
- **Waktu Proses:** **Telea** tercepat (< 1 detik/citra), diikuti **LaMa**, dan **Patch-Based SSD** menjadi yang paling lambat karena pencarian *patch* secara iteratif.

# Model Card: Hotel Booking Cancellation Predictor

- **Tujuan**: Memprediksi risiko pembatalan reservasi hotel (`is_canceled`).
- **Batas penggunaan**: Untuk estimasi risiko overbooking atau deposit. Penolakan reservasi memerlukan verifikasi staf.
- **Data**: Hotel Booking Demand 2015–2016 untuk model v1. Data 2017 menjadi batch evaluasi baru.
- **Metrik utama**: F1-score dengan ambang promosi minimal 0,78.
- **Risiko bias**: Performa dapat berbeda menurut musim dan negara asal tamu (`country`).

## Evaluasi pada batch 2017

Pipeline menggunakan 14 fitur numerik dan 6 fitur kategorikal. Nilai numerik
yang kosong diisi dengan median, lalu distandardisasi. Nilai kategorikal
yang kosong diisi dengan modus sebelum dilakukan one-hot encoding.

| XGBoost | Jumlah pohon | Kedalaman maksimum | Learning rate | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| v1 (Optuna trial 0) | 172 | 10 | 0,15444 | 0,6630 | 0,8375 |
| v2 | 220 | 8 | 0,08 | 0,7063 | 0,8754 |

Sebanyak 28.480 baris batch baru ditambahkan ke data latih v2. Sebanyak
12.207 baris sisanya digunakan untuk menguji kedua model. Promosi memerlukan
F1 minimal 0,78 dan lebih tinggi daripada champion. V2 memenuhi syarat kedua
saja sehingga v1 tetap menjadi champion.

Performa v1 pada batch baru lebih rendah daripada F1 uji awal 0,8031.
Evaluasi ini belum mengukur performa per kelompok tamu atau musim. Periksa
kesalahan prediksi pada tiap kelompok sebelum memperluas penggunaan model.

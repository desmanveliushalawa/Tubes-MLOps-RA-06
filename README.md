# Prediksi pembatalan reservasi hotel

## Monitoring dan evaluasi model v1 vs v2

Evidently mendeteksi perubahan distribusi pada 6 dari 20 fitur (30%) antara
47.221 baris data latih dan 40.687 baris tahun 2017. Angka ini di bawah
ambang 50% untuk drift keseluruhan dataset. Lihat [laporan HTML](reports/drift_report.html)
atau [hasil JSON](reports/drift_report.json).

Kedua model diuji pada 12.207 reservasi yang sama dari tahun 2017. Pembagian
batch mempertahankan proporsi kelas pembatalan dengan random_state 42.

| Model | Baris latih | F1 | ROC-AUC | Alias setelah evaluasi |
|---|---:|---:|---:|---|
| v1 · XGBoost Optuna | 47.221 | 0,6630 | 0,8375 | @champion |
| v2 · XGBoost | 75.701 | 0,7063 | 0,8754 | @challenger |

Tambahan 28.480 reservasi tahun 2017 dan perubahan parameter pada v2
menghasilkan kenaikan F1 sebesar 4,33 poin persentase. F1 v2 belum mencapai
ambang promosi 0,78 sehingga v1 tetap menjadi champion. Kedua model berada
di bawah ambang tersebut pada data evaluasi baru. F1 awal v1 sebesar 0,8031
berasal dari data uji M2 yang berbeda.

## Menjalankan M3

Gunakan environment dengan Evidently 0.7.23 dan pandas 2.3.3 untuk monitoring.
Siapkan train.parquet dan batch_new.parquet dalam data/processed. Untuk retraining,
jalankan MLflow di 127.0.0.1:5000 atau atur MLFLOW_TRACKING_URI ke registry
yang menyimpan hotel_cancellation_model dengan alias champion.

```powershell
python -m src.monitoring.check_drift
python -m src.models.retrain
```

Setiap retraining mendaftarkan versi baru. Hasil di atas berasal dari eksperimen
hotel-cancellation-retrain-v2, run `b8394b402672467f91538151da12655d`.
Lihat [kartu model](MODEL_CARD.md) untuk batas penggunaan.

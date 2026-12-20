# Hotel Booking Cancellation Prediction (MLOps Pipeline)

![CI](https://github.com/desmanveliushalawa/Tubes-MLOps-RA-06/actions/workflows/ci.yml/badge.svg)

Proyek akhir mata kuliah MLOps — **Kelompok 06 (Tubes-MLOps-RA-06)** untuk memprediksi pembatalan reservasi hotel (*hotel booking cancellation*) menggunakan pipeline MLOps end-to-end.

## Deskripsi Masalah & Dataset

Pembatalan reservasi hotel berdampak langsung pada manajemen okupansi dan pendapatan (*revenue management*). Model klasifikasi biner (`is_canceled`: `0` = tidak batal, `1` = batal) dilatih menggunakan dataset **Hotel Booking Demand** (Antonio et al., 2019 / Kaggle `jessemostipak/hotel-booking-demand`, lisensi **CC BY 4.0**) dengan fitur-fitur seperti `hotel`, `lead_time`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `adr`, `market_segment`, `deposit_type`, dan `total_of_special_requests`. Kolom *leakage* (`reservation_status`, `reservation_status_date`) dibuang sebelum training.

## Arsitektur Sistem

```text
Raw Data (DVC) ─▶ Validation (Pandera) ─▶ Preprocessing & Training (Scikit-Learn / XGBoost + Optuna)
                                                  │
                                                  ▼
                                         MLflow Tracking & Registry (@champion)
                                                  │
                                                  ▼
                                      FastAPI Serving (/health, /predict) + Docker Compose
                                                  │
                                                  ▼
                                   Evidently Drift Report + GitHub Actions CI (ruff, pytest, docker)
```

## Cara Menjalankan dari Nol

1. **Clone repository & masuk ke direktori proyek:**
   ```bash
   git clone https://github.com/desmanveliushalawa/Tubes-MLOps-RA-06.git
   cd Tubes-MLOps-RA-06
   ```

2. **Pull dataset & artefak DVC:**
   ```bash
   dvc pull
   ```

3. **Jalankan service MLflow & FastAPI dengan Docker Compose:**
   ```bash
   docker compose up --build -d
   ```

4. **Verifikasi endpoint:**
   - Health check: `http://localhost:8000/health`
   - Swagger UI: `http://localhost:8000/docs`
   - MLflow UI: `http://localhost:5000`

## Monitoring & Evaluasi Model (v1 vs v2)

Evidently mendeteksi perubahan distribusi pada 6 dari 20 fitur (30%) antara 47.221 baris data latih (`2015–2016`) dan 40.687 baris data tahun `2017`. Angka ini di bawah ambang 50% untuk drift keseluruhan dataset. Lihat [laporan HTML](reports/drift_report.html) atau [hasil JSON](reports/drift_report.json).

Kedua model diuji pada 12.207 reservasi yang sama dari tahun 2017 (`random_state: 42`):

| Model | Baris Latih | F1-Score | ROC-AUC | Alias Setelah Evaluasi |
| :--- | ---: | ---: | ---: | :--- |
| `v1` · XGBoost Optuna | 47.221 | 0,6630 | 0,8375 | `@champion` |
| `v2` · XGBoost | 75.701 | 0,7063 | 0,8754 | `@challenger` |

Tambahan 28.480 reservasi tahun 2017 dan penyesuaian parameter pada `v2` menghasilkan kenaikan F1 sebesar 4,33 poin persentase. F1 `v2` belum mencapai ambang promosi `0,78` pada batch baru sehingga `v1` tetap menjadi `@champion`. Lihat [MODEL_CARD.md](MODEL_CARD.md) untuk batas penggunaan model.

## Menjalankan Monitoring & Retraining (M3)

```powershell
python -m src.monitoring.check_drift
python -m src.models.retrain
```
## Laporan
https://drive.google.com/file/d/1_JkaNLVQ0dwgp2XEynOqyKMqpvDtrK6r/view?usp=sharing

## PPT
https://www.canva.com/design/DAHeRUQELx8/Y_GTfwAdw_MlMI5W6FpIYw/edit

## Video Demo

- Link Video Demo: *(akan ditambahkan pada Minggu 15)*

## Pembagian Tugas Kelompok 06

| Nama | NIM | Peran |
| :--- | :--- | :--- |
| Desman Velius Halawa | `123450114` | Project Manager & DVC Lead (`dvc.yaml`, review PR, Release `v1.0`) |
| Wan Nashwa Alhasni Yuska | `123450077` | Data Engineer (DVC dataset, validasi Pandera, split waktu) |
| Feby Wulandari | `123450046` | Data Analyst (EDA, `preprocess.py`, analisis drift Evidently, Retrain `v2`) |
| Gusti Putu Ferazka | `123450042` | ML Engineer (Training MLflow + Optuna) |
| Arini Putri Elendra | `123450069` | Deploy, QA & Docs Lead (FastAPI, Docker, `pytest`, GitHub Actions CI, `README.md`) |

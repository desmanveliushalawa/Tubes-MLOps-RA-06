# Hotel Booking Cancellation Prediction (MLOps Pipeline)

![CI](https://github.com/desmanveliushalawa/Tubes-MLOps-RA-06/actions/workflows/ci.yml/badge.svg)

Proyek akhir mata kuliah MLOps — **Kelompok 08 (Tubes-MLOps-RA-06)** untuk memprediksi pembatalan reservasi hotel (*hotel booking cancellation*) menggunakan pipeline MLOps end-to-end.

## Deskripsi Masalah & Dataset

Pembatalan reservasi hotel berdampak langsung pada manajemen okupansi dan pendapatan (*revenue management*). Model klasifikasi biner (`is_canceled`: `0` = tidak batal, `1` = batal) dilatih menggunakan dataset **Hotel Booking Demand** dengan fitur-fitur seperti `hotel`, `lead_time`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `adr`, `market_segment`, `deposit_type`, dan `total_of_special_requests`.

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

## Perbandingan Model (v1 vs v2)

| Versi | Deskripsi | Status |
| :--- | :--- | :--- |
| `v1` | Baseline model pada data awal | Archived / Baseline |
| `v2` | Retrained model setelah evaluasi drift | `@champion` |

## Video Demo

- Link Video Demo: *(akan ditambahkan pada Minggu 15)*

## Pembagian Tugas Kelompok 08

| Nama | NIM | Peran |
| :--- | :--- | :--- |
| Arini Putri Elendra | 123450069 | Deploy, QA & Docs Lead (FastAPI, Docker, pytest, GitHub Actions CI, README) |
| Anggota 2 | - | Data & DVC Pipeline |
| Anggota 3 | - | EDA & Preprocessing |
| Anggota 4 | - | Modeling & MLflow Tracking |
| Anggota 5 | - | Drift Monitoring & Retraining |

# PabrikSiaga — Website Prediksi Kegagalan Mesin

Website prediksi *predictive maintenance* yang dibangun dari model machine learning
pada proyek `PabrikSiaga.ipynb`. Backend **FastAPI (Python)** memuat model XGBoost `.pkl` asli;
frontend **HTML/CSS/JS** murni (tanpa framework).

## Fitur
- **Prediksi Manual** — form parameter mesin → probabilitas gagal (gauge) + tingkat risiko
  + **penjelasan SHAP** (faktor pendorong keputusan).
- **Prediksi Massal (CSV)** — unggah CSV banyak mesin → ringkasan + tabel per-mesin, bisa difilter.

## Cara Menjalankan

Klik dua kali **`JALANKAN.bat`**, atau lewat terminal:

```powershell
cd D:\Compfest\Code\webapp
..\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Lalu buka browser: **http://127.0.0.1:8000**

## Catatan Teknis
- **Model aktif: XGBoost** dari berkas `xgboost_predictive_maintenance.pkl`
  (sklearn `Pipeline` = `preprocessor` + `XGBClassifier`). Model `.joblib` lama
  (`failure_model.joblib`, `pabriksiaga_xgboost_pipeline.joblib`) sudah **tidak dipakai**.
  Berkas dicari berurutan di `D:\Compfest\`, lalu `Code\`, lalu `Code\webapp\`.
  > Meski berekstensi `.pkl`, berkas ini ditulis dengan `joblib.dump` (mengandung blok
  > array NumPy mentah), sehingga `pickle.load` gagal. Backend mencoba `pickle.load`
  > lebih dulu lalu otomatis jatuh ke `joblib.load`.
- Environment terisolasi ada di `..\.venv` (Python 3.12, scikit-learn 1.6.1 — sesuai
  `requirements-model.txt` agar model bisa di-*unpickle*).
- **Model ini hanya memakai 6 kolom mentah** (`Type`, suhu udara, suhu proses, rpm,
  torsi, keausan alat) — *tanpa* fitur turunan. Backend membaca daftar fitur langsung
  dari `pipeline.feature_names_in_`, jadi bila nanti dipakai model yang butuh fitur
  turunan (selisih suhu, proksi daya mekanik, rasio torsi/rpm), fitur itu dihitung
  otomatis dan chip-nya muncul kembali di UI.
- Halaman **Dasbor performa model sudah dihapus** agar situs terasa seperti produk
  nyata, bukan laporan eksperimen. `/api/config` juga tidak lagi mengirim metrik.
  Angka `test_metrics` tetap tersimpan di `feature_config.json` sebagai catatan
  internal — dan angka itu **masih milik model v1.0.0**, belum diperbarui untuk
  model `.pkl` ini.

## Endpoint API
| Method | Path | Fungsi |
|--------|------|--------|
| GET  | `/api/config`        | metadata model & skema input |
| POST | `/api/predict`       | prediksi 1 mesin + SHAP |
| POST | `/api/predict-batch` | prediksi CSV (multipart `file`) |
| GET  | `/api/sample-csv`    | unduh template CSV |

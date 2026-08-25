# PabrikSiaga

**Prediksi dini kegagalan mesin produksi berbasis XGBoost.**

PabrikSiaga membaca enam parameter sensor mesin dan mengembalikan probabilitas
mesin tersebut akan mengalami kegagalan, lengkap dengan penjelasan faktor
pendorongnya (SHAP). Tujuannya sederhana: memindahkan perawatan dari *reaktif*
(memperbaiki setelah mesin berhenti) menjadi *prediktif* (menjadwalkan inspeksi
sebelum mesin berhenti).

Kategori tema: **Smart Manufacturing** — penerapan AI di proses pengolahan dan
operasi pabrik.

---

## Menjalankan dengan Docker (disarankan)

Prasyarat: Docker Desktop / Docker Engine dengan plugin Compose.

```bash
git clone https://github.com/mslmnaa/PabrikSiaga.git
cd PabrikSiaga
docker compose up --build
```

Build pertama memakan waktu beberapa menit karena memasang scikit-learn,
xgboost, dan shap. Setelah muncul baris `Uvicorn running on http://0.0.0.0:8000`,
buka:

**http://localhost:8000**

Bila port 8000 sudah dipakai layanan lain, jalankan di port berbeda:

```bash
PORT=8080 docker compose up --build     # lalu buka http://localhost:8080
```

Menghentikan:

```bash
docker compose down
```

### Verifikasi cepat tanpa browser

```bash
# metadata model
curl http://localhost:8000/api/config

# satu prediksi
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Type":"M","Air temperature [K]":302.0,"Process temperature [K]":311.0,"Rotational speed [rpm]":1300,"Torque [Nm]":68.0,"Tool wear [min]":220}'
```

Prediksi di atas seharusnya mengembalikan probabilitas ~0.997 dengan tingkat
risiko `TINGGI`.

---

## Menjalankan tanpa Docker

Butuh Python 3.12 (versi yang sama dengan environment pelatihan model).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd Code/webapp
uvicorn main:app --host 127.0.0.1 --port 8000
```

Di Windows tersedia jalan pintas: klik dua kali `Code/webapp/JALANKAN.bat`.

---

## Cara kerja sistem

```
Input pengguna (6 parameter sensor)
        │
        ▼
  FastAPI  ──►  sklearn Pipeline
                  ├─ preprocessor : OneHotEncoder(Type) + StandardScaler(numerik)
                  └─ model        : XGBClassifier
        │
        ├──►  probabilitas kegagalan 0–100%
        ├──►  tingkat risiko (ambang 0.63)
        └──►  kontribusi tiap fitur via SHAP TreeExplainer
```

**Parameter masukan** — Tipe mesin (`L`/`M`/`H`), suhu udara (K), suhu proses (K),
kecepatan rotasi (rpm), torsi (Nm), keausan alat (menit).

**Keluaran** — probabilitas kegagalan, label risiko (`AMAN` / `PERLU DIPANTAU` /
`WASPADA` / `TINGGI`), dan daftar faktor pendorong keputusan.

Backend membaca daftar fitur langsung dari `pipeline.feature_names_in_`, sehingga
model dapat ditukar tanpa mengubah kode selama antarmuka masukannya konsisten.

---

## Fitur

- **Prediksi Manual** — form parameter mesin menghasilkan probabilitas kegagalan
  (gauge), tingkat risiko, dan panel penjelasan SHAP.
- **Prediksi Massal** — unggah CSV berisi banyak mesin, dapatkan ringkasan
  distribusi risiko serta tabel per-mesin yang dapat difilter.

Ruang lingkup sengaja dijaga pada alur interaksi inti: satu masukan pengguna,
satu keluaran AI. Tidak ada dashboard analitik, otentikasi, maupun halaman
riwayat.

---

## Endpoint API

| Method | Path | Fungsi |
|--------|------|--------|
| `GET`  | `/api/config`        | metadata model, skema input, ambang keputusan |
| `POST` | `/api/predict`       | prediksi satu mesin + penjelasan SHAP |
| `POST` | `/api/predict-batch` | prediksi banyak mesin dari CSV (multipart `file`) |
| `GET`  | `/api/sample-csv`    | unduh template CSV prediksi massal |

---

## Model

| | |
|---|---|
| Algoritma | XGBoost (`XGBClassifier`) di dalam `sklearn.Pipeline` |
| Berkas | `xgboost_predictive_maintenance.pkl` |
| Dataset | [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (10.000 baris, publik) |
| Target | `Machine failure` |
| Ambang keputusan | 0.63 |
| Preprocessing | `OneHotEncoder` untuk `Type`, `StandardScaler` untuk 5 fitur numerik |

Meski berekstensi `.pkl`, berkas model ditulis dengan `joblib.dump` sehingga
mengandung blok array NumPy mentah. Backend mencoba `pickle.load` lebih dulu lalu
otomatis jatuh ke `joblib.load` — lihat `_read_model_file()` di
`Code/webapp/main.py`.

Proses eksplorasi data, rekayasa fitur, dan pelatihan model
terdokumentasi di `Code/PabrikSiaga.ipynb`.

---

## Struktur repositori

```
.
├── Dockerfile                          # image aplikasi
├── docker-compose.yml                  # orkestrasi satu layanan
├── requirements.txt                    # dependensi runtime (versi terkunci)
├── ai4i2020.csv                        # dataset pelatihan
├── xgboost_predictive_maintenance.pkl  # model aktif
└── Code
    ├── PabrikSiaga.ipynb               # notebook pelatihan & evaluasi
    ├── feature_config.json             # metadata fitur, ambang, catatan metrik
    ├── requirements-model.txt          # dependensi khusus notebook
    └── webapp
        ├── main.py                     # backend FastAPI + inferensi + SHAP
        ├── run_server.py               # runner uvicorn
        ├── JALANKAN.bat                # jalan pintas Windows
        └── static                      # frontend HTML/CSS/JS tanpa framework
```

---

## Konvensi pengembangan

Pesan commit mengikuti [Conventional Commits](https://www.conventionalcommits.org):
`feat:` untuk fungsionalitas baru, `fix:` untuk perbaikan bug, `refactor:` untuk
perubahan struktur kode, `docs:` untuk dokumentasi, `chore:` untuk konfigurasi.

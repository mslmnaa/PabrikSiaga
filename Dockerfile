# PabrikSiaga — prediksi dini kegagalan mesin (predictive maintenance)
#
# Python 3.12 dipilih agar sama dengan environment saat model dilatih,
# sehingga berkas .pkl dapat dimuat tanpa peringatan versi.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependensi dipasang lebih dulu agar layer cache tidak ikut terinvalidasi
# setiap kali kode aplikasi berubah.
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Struktur direktori dipertahankan persis seperti di repositori karena
# backend mencari berkas model relatif terhadap lokasi main.py.
COPY Code/ ./Code/
COPY xgboost_predictive_maintenance.pkl ./
COPY ai4i2020.csv ./

WORKDIR /app/Code/webapp

EXPOSE 8000

# curl tidak tersedia pada image slim, jadi health check memakai urllib.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/config').read()" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

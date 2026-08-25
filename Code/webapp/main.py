"""
PabrikSiaga - Backend FastAPI
Sistem prediksi kegagalan mesin (predictive maintenance) berbasis model ML.

Menjalankan:
    uvicorn main:app --reload
atau gunakan run_server.py di root proyek.
"""

from __future__ import annotations

import io
import json
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Lokasi berkas
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent          # D:/Compfest/Code
PROJECT_ROOT = ROOT.parent                              # D:/Compfest
STATIC_DIR = Path(__file__).resolve().parent / "static"

CONFIG_PATH = ROOT / "feature_config.json"

# Model aktif: berkas .pkl XGBoost. Dicari di beberapa lokasi yang masuk akal
# supaya berkas boleh diletakkan di root proyek, di folder Code/, atau di webapp/.
MODEL_FILENAME = "xgboost_predictive_maintenance.pkl"
MODEL_SEARCH_PATHS = [
    PROJECT_ROOT / MODEL_FILENAME,
    ROOT / MODEL_FILENAME,
    Path(__file__).resolve().parent / MODEL_FILENAME,
]

# ---------------------------------------------------------------------------
# Konfigurasi fitur
# ---------------------------------------------------------------------------
with open(CONFIG_PATH, encoding="utf-8") as f:
    CONFIG: Dict[str, Any] = json.load(f)

# Daftar fitur final ditentukan oleh model yang dimuat (lihat load_model());
# konfigurasi hanya jadi cadangan bila model tidak menyimpan nama fiturnya.
CONFIG_FEATURE_COLUMNS: List[str] = CONFIG["feature_columns"]
THRESHOLD: float = float(CONFIG.get("prediction_threshold", 0.5))

# Input mentah yang diminta dari pengguna (sebelum feature engineering)
RAW_INPUTS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# Rentang wajar berdasarkan dataset AI4I 2020 (untuk validasi & nilai default UI)
INPUT_META = {
    "Type": {"label": "Tipe Mesin", "kind": "categorical",
             "options": ["L", "M", "H"], "default": "L",
             "help": "Kualitas produk: L (rendah), M (sedang), H (tinggi)"},
    "Air temperature [K]": {"label": "Suhu Udara", "unit": "K", "kind": "number",
                            "min": 295.0, "max": 305.0, "step": 0.1, "default": 298.1},
    "Process temperature [K]": {"label": "Suhu Proses", "unit": "K", "kind": "number",
                                "min": 305.0, "max": 314.0, "step": 0.1, "default": 308.6},
    "Rotational speed [rpm]": {"label": "Kecepatan Rotasi", "unit": "rpm", "kind": "number",
                               "min": 1100.0, "max": 2900.0, "step": 1.0, "default": 1551.0},
    "Torque [Nm]": {"label": "Torsi", "unit": "Nm", "kind": "number",
                    "min": 3.0, "max": 77.0, "step": 0.1, "default": 42.8},
    "Tool wear [min]": {"label": "Keausan Alat", "unit": "min", "kind": "number",
                        "min": 0.0, "max": 260.0, "step": 1.0, "default": 108.0},
}

# Nama fitur ramah-manusia untuk tampilan SHAP
FEATURE_LABEL_ID = {
    "Type": "Tipe Mesin",
    "Air temperature [K]": "Suhu Udara",
    "Process temperature [K]": "Suhu Proses",
    "Rotational speed [rpm]": "Kecepatan Rotasi",
    "Torque [Nm]": "Torsi",
    "Tool wear [min]": "Keausan Alat",
    "Temperature difference [K]": "Selisih Suhu",
    "Mechanical power proxy": "Proksi Daya Mekanik",
    "Torque RPM ratio": "Rasio Torsi/RPM",
}


def humanize_feature(raw_name: str) -> str:
    """Ubah nama fitur hasil ColumnTransformer menjadi label ID yang enak dibaca."""
    name = raw_name
    for prefix in ("numerical__", "numeric__", "categorical__", "cat__",
                   "num__", "remainder__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    # OneHotEncoder menghasilkan mis. "Type_L"
    if name.startswith("Type_"):
        return f"Tipe Mesin = {name.split('_', 1)[1]}"
    return FEATURE_LABEL_ID.get(name, name)


# ---------------------------------------------------------------------------
# Feature engineering (identik dengan notebook)
# ---------------------------------------------------------------------------
ENGINEERED_COLUMNS = [
    "Temperature difference [K]",
    "Mechanical power proxy",
    "Torque RPM ratio",
]


def build_features(df: pd.DataFrame,
                   columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Hitung fitur turunan lalu ambil hanya kolom yang diminta model."""
    data = df.copy()
    data["Temperature difference [K]"] = (
        data["Process temperature [K]"] - data["Air temperature [K]"]
    )
    data["Mechanical power proxy"] = (
        data["Rotational speed [rpm]"] * data["Torque [Nm]"]
    )
    data["Torque RPM ratio"] = (
        data["Torque [Nm]"] / data["Rotational speed [rpm]"].clip(lower=1)
    )
    return data[columns if columns is not None else FEATURE_COLUMNS]


SAMPLE_ROW = {
    "Type": "L", "Air temperature [K]": 298.1,
    "Process temperature [K]": 308.6, "Rotational speed [rpm]": 1551,
    "Torque [Nm]": 42.8, "Tool wear [min]": 0,
}


def model_feature_columns(pipe) -> List[str]:
    """Ambil daftar kolom masukan yang benar-benar diharapkan pipeline."""
    names = getattr(pipe, "feature_names_in_", None)
    if names is None:
        pre = getattr(pipe, "named_steps", {}).get("preprocessor")
        names = getattr(pre, "feature_names_in_", None)
    if names is not None:
        return [str(n) for n in names]
    return list(CONFIG_FEATURE_COLUMNS)


def _read_model_file(path: Path):
    """Baca berkas model .pkl.

    Berkas .pkl hasil `joblib.dump` menyisipkan blok array NumPy mentah yang
    tidak terbaca oleh `pickle` biasa, jadi pickle dicoba lebih dulu dan
    joblib dipakai sebagai cadangan.
    """
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except Exception as exc:  # noqa: BLE001
        print(f"[PabrikSiaga] pickle.load gagal ({exc}); memakai joblib.load ...")
        import joblib

        return joblib.load(path)


# ---------------------------------------------------------------------------
# Muat model XGBoost (.pkl)
# ---------------------------------------------------------------------------
def load_model():
    errors = []
    for path in MODEL_SEARCH_PATHS:
        if not path.exists():
            errors.append(f"berkas tidak ditemukan: {path}")
            continue
        try:
            pipe = _read_model_file(path)
            cols = model_feature_columns(pipe)
            # uji cepat
            pipe.predict_proba(build_features(pd.DataFrame([SAMPLE_ROW]), cols))
            print(f"[PabrikSiaga] Model aktif: XGBoost ({path})")
            print(f"[PabrikSiaga] Fitur masukan model: {cols}")
            return pipe, "XGBoost", cols
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
            print(f"[PabrikSiaga] Gagal memuat {path}: {exc}")
    raise RuntimeError(
        f"Model '{MODEL_FILENAME}' tidak bisa dimuat:" + chr(10) + chr(10).join(errors)
    )


MODEL, ACTIVE_MODEL_NAME, FEATURE_COLUMNS = load_model()

# Fitur turunan yang benar-benar dipakai model ini (bisa kosong)
ACTIVE_ENGINEERED = [c for c in ENGINEERED_COLUMNS if c in FEATURE_COLUMNS]

# Siapkan explainer SHAP (khusus model tree)
_EXPLAINER = None
_FEATURE_NAMES_OUT: Optional[List[str]] = None
try:
    import shap

    _pre = MODEL.named_steps["preprocessor"]
    _est = MODEL.named_steps["model"]
    _FEATURE_NAMES_OUT = list(_pre.get_feature_names_out())
    _EXPLAINER = shap.TreeExplainer(_est)
    print("[PabrikSiaga] SHAP explainer siap.")
except Exception as exc:  # noqa: BLE001
    print(f"[PabrikSiaga] SHAP tidak aktif: {exc}")


def compute_shap(features_df: pd.DataFrame) -> Optional[List[Dict[str, Any]]]:
    """Kembalikan kontribusi tiap fitur (untuk 1 baris) terhadap kelas 'gagal'."""
    if _EXPLAINER is None or _FEATURE_NAMES_OUT is None:
        return None
    try:
        pre = MODEL.named_steps["preprocessor"]
        transformed = pre.transform(features_df)
        vals = _EXPLAINER.shap_values(transformed)
        arr = np.array(vals)
        # Bentuk bisa (n,f), list[2], atau (n,f,2) tergantung versi/algoritma
        if isinstance(vals, list):
            arr = np.array(vals[1])
        elif arr.ndim == 3:
            arr = arr[:, :, 1]
        row = arr[0]
        contribs = []
        for name, val in zip(_FEATURE_NAMES_OUT, row):
            contribs.append({
                "feature": humanize_feature(name),
                "value": float(val),
            })
        # Gabung one-hot Type menjadi satu entri "Tipe Mesin" (jumlahkan)
        merged: Dict[str, float] = {}
        for c in contribs:
            key = "Tipe Mesin" if c["feature"].startswith("Tipe Mesin") else c["feature"]
            merged[key] = merged.get(key, 0.0) + c["value"]
        result = [{"feature": k, "value": v} for k, v in merged.items()]
        result.sort(key=lambda x: abs(x["value"]), reverse=True)
        return result
    except Exception as exc:  # noqa: BLE001
        print(f"[PabrikSiaga] compute_shap error: {exc}")
        return None


# ---------------------------------------------------------------------------
# Skema request
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    Type: str = Field(default="L")
    air_temperature: float = Field(..., alias="Air temperature [K]")
    process_temperature: float = Field(..., alias="Process temperature [K]")
    rotational_speed: float = Field(..., alias="Rotational speed [rpm]")
    torque: float = Field(..., alias="Torque [Nm]")
    tool_wear: float = Field(..., alias="Tool wear [min]")

    model_config = {"populate_by_name": True}


def risk_level(prob: float) -> Dict[str, str]:
    if prob >= 0.66:
        return {"level": "TINGGI", "code": "high"}
    if prob >= THRESHOLD:
        return {"level": "WASPADA", "code": "medium"}
    if prob >= 0.30:
        return {"level": "PERLU DIPANTAU", "code": "watch"}
    return {"level": "AMAN", "code": "low"}


# ---------------------------------------------------------------------------
# Aplikasi
# ---------------------------------------------------------------------------
app = FastAPI(title="PabrikSiaga API", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


@app.get("/api/config")
def get_config():
    return {
        "model_active": ACTIVE_MODEL_NAME,
        "model_name": CONFIG.get("model_name"),
        "model_version": CONFIG.get("model_version"),
        "threshold": THRESHOLD,
        "target": CONFIG.get("target"),
        "raw_inputs": RAW_INPUTS,
        "input_meta": INPUT_META,
        "feature_columns": FEATURE_COLUMNS,
        "engineered_features": ACTIVE_ENGINEERED,
        "shap_available": _EXPLAINER is not None,
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    raw = {
        "Type": req.Type,
        "Air temperature [K]": req.air_temperature,
        "Process temperature [K]": req.process_temperature,
        "Rotational speed [rpm]": req.rotational_speed,
        "Torque [Nm]": req.torque,
        "Tool wear [min]": req.tool_wear,
    }
    try:
        feats = build_features(pd.DataFrame([raw]))
        prob = float(MODEL.predict_proba(feats)[0, 1])
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Gagal prediksi: {exc}")

    rl = risk_level(prob)
    return {
        "probability": prob,
        "prediction": int(prob >= THRESHOLD),
        "threshold": THRESHOLD,
        "risk": rl,
        "engineered": {
            col: float(feats[col].iloc[0]) for col in ACTIVE_ENGINEERED
        },
        "explanation": compute_shap(feats),
    }


@app.post("/api/predict-batch")
async def predict_batch(file: UploadFile = File(...)):
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"CSV tidak terbaca: {exc}")

    missing = [c for c in RAW_INPUTS if c not in df.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Kolom wajib tidak ada: {missing}. Kolom diperlukan: {RAW_INPUTS}",
        )

    try:
        feats = build_features(df)
        probs = MODEL.predict_proba(feats)[:, 1]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Gagal prediksi batch: {exc}")

    rows = []
    for i, p in enumerate(probs):
        p = float(p)
        rl = risk_level(p)
        rows.append({
            "index": int(i),
            "Type": str(df.iloc[i]["Type"]),
            "probability": p,
            "prediction": int(p >= THRESHOLD),
            "risk": rl["level"],
            "risk_code": rl["code"],
        })

    total = len(rows)
    flagged = int(sum(1 for r in rows if r["prediction"] == 1))
    dist = {"low": 0, "watch": 0, "medium": 0, "high": 0}
    for r in rows:
        dist[r["risk_code"]] += 1

    return {
        "total": total,
        "flagged": flagged,
        "healthy": total - flagged,
        "flagged_pct": round(100 * flagged / total, 1) if total else 0,
        "distribution": dist,
        "rows": rows,
    }


@app.get("/api/sample-csv", response_class=PlainTextResponse)
def sample_csv():
    sample = pd.DataFrame([
        {"Type": "L", "Air temperature [K]": 298.1, "Process temperature [K]": 308.6,
         "Rotational speed [rpm]": 1551, "Torque [Nm]": 42.8, "Tool wear [min]": 0},
        {"Type": "M", "Air temperature [K]": 302.0, "Process temperature [K]": 311.0,
         "Rotational speed [rpm]": 1300, "Torque [Nm]": 68.0, "Tool wear [min]": 220},
        {"Type": "H", "Air temperature [K]": 300.0, "Process temperature [K]": 309.5,
         "Rotational speed [rpm]": 2100, "Torque [Nm]": 25.0, "Tool wear [min]": 190},
        {"Type": "L", "Air temperature [K]": 297.5, "Process temperature [K]": 308.0,
         "Rotational speed [rpm]": 1450, "Torque [Nm]": 49.0, "Tool wear [min]": 15},
    ])
    return sample.to_csv(index=False)


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

@echo off
REM ==== Jalankan website PabrikSiaga ====
cd /d "%~dp0"
echo Memulai server PabrikSiaga...
echo Buka browser ke: http://127.0.0.1:8000
echo (Tekan Ctrl+C untuk berhenti)
"..\.venv\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8001
pause

"""Jalankan server PabrikSiaga.  python run_server.py"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=False)

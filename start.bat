@echo off
rem SKINORA quick start for Windows. Needs Python 3.10+ (and Node.js only to rebuild the web app).
cd /d "%~dp0backend"
if not exist ..\venv python -m venv ..\venv
call ..\venv\Scripts\activate.bat
python -m pip install -q -r requirements.txt || exit /b 1
start "" http://127.0.0.1:8000
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

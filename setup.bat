@echo off
cd /d "%~dp0"
if not exist .venv py -3.11 -m venv .venv
if not exist .venv\Scripts\python.exe goto failed
.venv\Scripts\python -m pip install -r requirements.txt || goto failed
.venv\Scripts\python -m pip install --no-deps face_recognition==1.3.0 || goto failed
echo Setup complete. Start the system with run.bat
pause
exit /b 0
:failed
echo Setup failed. Python 3.11 and an internet connection are needed.
pause
exit /b 1

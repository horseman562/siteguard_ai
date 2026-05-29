@echo off
echo ================================
echo   SiteGuard AI - PPE Detector
echo ================================

:: Check if venv exists, if not create and install
if not exist "venv\Scripts\python.exe" (
    echo Setting up virtual environment...
    python -m venv venv
    echo Installing dependencies...
    venv\Scripts\pip install -r requirements.txt
    echo Setup complete!
)

echo Starting SiteGuard AI...
venv\Scripts\python.exe src/gui.py
pause
